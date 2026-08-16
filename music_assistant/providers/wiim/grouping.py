"""Native multiroom topology coordinator shared by both WiiM backends."""

from __future__ import annotations

import asyncio
import time
from enum import StrEnum
from typing import TYPE_CHECKING, cast

from music_assistant_models.errors import PlayerCommandFailed
from pywiim import WiiMError
from wiim.exceptions import WiimException

from .constants import BACKEND_GENERIC, BACKEND_OFFICIAL
from .helpers import match_slave_uuid_to_player_id

if TYPE_CHECKING:
    from pywiim import WiiMClient
    from pywiim.models import DeviceGroupInfo, DeviceInfo

    from .linkplay_player import LinkPlayPlayer
    from .player import WiimPlayer
    from .provider import WiimProvider

    # Either backend's player; both expose the small grouping surface used here.
    type NativePlayer = WiimPlayer | LinkPlayPlayer

# A native leader's slave list is only re-read this often on the ordinary player
# poll; forced refreshes (grouping commands, RenderingControl slave events, moves)
# bypass the TTL so a real change is never delayed by it.
OFFICIAL_SLAVE_TTL = 60.0

# A device accepts a grouping command before its role has propagated, so membership
# is polled up to this long (covering router-based ~1s and legacy Wi-Fi Direct ~10s
# propagation) before a still-mismatched role is declared a no-op.
VERIFY_MAX_WAIT = 10.0
VERIFY_POLL_INTERVAL = 1.0

# Registration/availability announcements are coalesced into a single IO-free
# reconcile so a burst of them heals discovery-order misses just once.
RECONCILE_DEBOUNCE = 1.0
RECONCILE_TASK_ID = "wiim_native_reconcile"

_NATIVE_BACKENDS = (BACKEND_OFFICIAL, BACKEND_GENERIC)


class NativeGroupRole(StrEnum):
    """A player's role in the native multiroom topology."""

    LEADER = "leader"
    FOLLOWER = "follower"
    STANDALONE = "standalone"


class NativeGroupCoordinator:
    """
    The single native topology authority across both WiiM backends.

    It owns which players are leaders, followers or standalone and who belongs to
    which group; the official SDK and pywiim remain the playback/state authorities.
    Topology is rebuilt from the raw slave-uuid lists that leaders report (official
    leaders read over a command-only client, generic leaders push theirs from their
    existing poll) and resolved against the currently registered players, so a
    discovery-order miss self-heals on the next reconcile.
    """

    def __init__(self, provider: WiimProvider) -> None:
        """Initialize the coordinator for a provider instance."""
        self._provider = provider
        self._mass = provider.mass
        self._lock = asyncio.Lock()
        # leader player_id -> raw slave uuids from its last successful topology read
        self._raw_slaves: dict[str, list[str]] = {}
        self._refreshed_at: dict[str, float] = {}
        # per-leader lock so overlapping refreshes cannot apply out of order
        self._refresh_locks: dict[str, asyncio.Lock] = {}
        # players that report themselves as a follower (of a possibly unknown leader)
        self._self_follower: set[str] = set()
        # atomically rebuilt indexes; readers see a consistent snapshot between awaits
        self._members: dict[str, list[str]] = {}
        self._reverse: dict[str, str] = {}
        self._role: dict[str, NativeGroupRole] = {}

    # --- Topology queries (lock-free, read the last rebuilt snapshot) ---

    def role_of(self, player_id: str) -> NativeGroupRole:
        """Return the native topology role of a player."""
        return self._role.get(player_id, NativeGroupRole.STANDALONE)

    def members_of(self, player_id: str) -> list[str]:
        """
        Return the group member ids for a leader (leader first), else an empty list.

        :param player_id: The player whose managed members to return.
        """
        return list(self._members.get(player_id, ()))

    def leader_of(self, player_id: str) -> str | None:
        """Return the leader a follower belongs to, or None when not a follower."""
        return self._reverse.get(player_id)

    def can_group_with(self, player: NativePlayer) -> set[str]:
        """
        Return every available peer of either backend this player may group with.

        Core applies the final grouping filter (already-grouped leaders, self), so
        this only widens the candidate set to all compatible available players.

        :param player: The player requesting its grouping candidates.
        """
        return {
            peer.player_id
            for peer in self._native_players()
            if peer.available
            and peer.player_id != player.player_id
            and self.role_of(peer.player_id) != NativeGroupRole.FOLLOWER
        }

    # --- Topology feeders ---

    def set_self_role(self, player_id: str, is_follower: bool) -> bool:
        """
        Record a player's own report of whether it is a follower.

        This is the fallback for a device following a leader MA has not discovered:
        the leader never lists it here, but the device itself knows it is grouped.
        The recorded value only takes effect on the next reconcile.

        :param player_id: The player reporting its own role.
        :param is_follower: Whether the device reports itself as a follower.
        :return: Whether this changed the player's recorded self-follower state.
        """
        if is_follower:
            if player_id in self._self_follower:
                return False
            self._self_follower.add(player_id)
            return True
        if player_id not in self._self_follower:
            return False
        self._self_follower.discard(player_id)
        return True

    def set_leader_slaves(self, player_id: str, raw_slave_uuids: list[str]) -> bool:
        """
        Record a leader's raw slave-uuid list from a topology read.

        :param player_id: The leader that reported the slave list.
        :param raw_slave_uuids: The slave uuids exactly as the device reported them.
        :return: Whether the recorded list differs from the previously cached one.
        """
        changed = self._raw_slaves.get(player_id) != raw_slave_uuids
        self._raw_slaves[player_id] = raw_slave_uuids
        self._refreshed_at[player_id] = time.monotonic()
        return changed

    async def refresh_leader(self, player: NativePlayer, *, force: bool = False) -> bool:
        """
        Re-read a player's live group state over its command client and reconcile.

        A single ``get_device_group_info`` read yields both the device's own role
        (the self-follower signal) and, when it leads, its slave list. Reads for one
        player are serialized so overlapping refreshes cannot apply an older response
        after a newer one, and a failed read keeps the previous state so a temporarily
        unreachable device loses neither its members nor its self-role.

        :param player: The player whose live group state to read.
        :param force: Read now even if the slow TTL has not elapsed.
        :return: Whether a fresh group state was actually read and applied.
        """
        if not player.native_ip:
            # no address to command yet (never seen or currently unavailable)
            return False
        lock = self._refresh_locks.setdefault(player.player_id, asyncio.Lock())
        async with lock:
            # re-check the TTL inside the lock: a concurrent refresh may have just run
            if not force and (
                time.monotonic() - self._refreshed_at.get(player.player_id, 0.0)
                < OFFICIAL_SLAVE_TTL
            ):
                return False
            try:
                info = await player.make_command_client().get_device_group_info()
            except WiiMError as err:
                self._provider.logger.debug(
                    "Failed to read group state for %s: %s", player.player_id, err
                )
                return False
            # the player may have been unregistered/replaced during the await; never
            # apply a stale device response to a different registered instance
            if self._mass.players.get_player(player.player_id) is not player:
                return False
            self.set_self_role(player.player_id, info.role == "slave")
            raw = list(info.slave_uuids) if info.role == "master" else []
            self.set_leader_slaves(player.player_id, raw)
        await self.reconcile()
        return True

    def unregister(self, player_id: str) -> None:
        """Drop a permanently removed player from the topology cache."""
        self._raw_slaves.pop(player_id, None)
        self._refreshed_at.pop(player_id, None)
        self._refresh_locks.pop(player_id, None)
        self._self_follower.discard(player_id)

    def schedule_reconcile(self) -> None:
        """Schedule a debounced reconcile, coalescing bursts into one rebuild."""
        self._mass.call_later(RECONCILE_DEBOUNCE, self.reconcile, task_id=RECONCILE_TASK_ID)

    async def reconcile(self) -> None:
        """Rebuild the topology indexes from the cached slave lists and notify changes."""
        async with self._lock:
            self._rebuild()

    # --- Grouping commands ---

    async def set_members(
        self,
        leader: NativePlayer,
        player_ids_to_add: list[str] | None,
        player_ids_to_remove: list[str] | None,
    ) -> None:
        """
        Add or remove native group members for a leader, spanning both backends.

        Same-backend operations keep their native path; a cross-backend member is
        joined or removed by commanding the follower directly. Every operation is
        verified against the follower's live role and raises on a no-op.

        :param leader: The player the grouping command was issued on.
        :param player_ids_to_add: Player ids to join to this leader's group.
        :param player_ids_to_remove: Player ids to remove from this leader's group.
        """
        try:
            for member_id in player_ids_to_add or []:
                await self._join(leader, self._require_member(member_id))
            for member_id in player_ids_to_remove or []:
                await self._leave(leader, self._require_member(member_id))
        finally:
            await self.refresh_leader(leader, force=True)

    # --- Private helpers ---

    def _native_players(self) -> list[NativePlayer]:
        """Return this provider's players that belong to either native backend."""
        return [
            cast("NativePlayer", player)
            for player in self._provider.players
            if getattr(player, "native_backend", None) in _NATIVE_BACKENDS
        ]

    def _rebuild(self) -> None:
        """Recompute roles and membership, then push state to every changed player."""
        registered: dict[str, NativePlayer] = {
            player.player_id: player for player in self._native_players()
        }
        # a fresh topology read for an unregistered player can never arrive, so its
        # cached slave list (and self-reported role) is stale forever: drop it here.
        for stale_id in [pid for pid in self._raw_slaves if pid not in registered]:
            self.unregister(stale_id)
        for stale_id in [pid for pid in self._self_follower if pid not in registered]:
            self._self_follower.discard(stale_id)

        candidate_members: dict[str, list[str]] = {}
        for leader_id, raw in self._raw_slaves.items():
            resolved = [
                member_id
                for uuid in raw
                if (member_id := match_slave_uuid_to_player_id(uuid, registered)) is not None
                and member_id != leader_id
            ]
            if resolved:
                candidate_members[leader_id] = resolved

        # a follower can be claimed by only one leader: while a moved device's old
        # leader still has it in its (not-yet-refreshed) cached list, the most
        # recently refreshed leader wins so one player never shows in two groups.
        # Ties break on the leader id so the winner is fully deterministic.
        owner: dict[str, str] = {}
        for leader_id, resolved in candidate_members.items():
            leader_key = (self._refreshed_at.get(leader_id, 0.0), leader_id)
            for member_id in resolved:
                incumbent = owner.get(member_id)
                if incumbent is None or leader_key > (
                    self._refreshed_at.get(incumbent, 0.0),
                    incumbent,
                ):
                    owner[member_id] = leader_id

        # a device that is itself another leader's follower cannot also be a leader;
        # its own (stale) slave list is ignored so nested/ghost groups never form.
        members: dict[str, list[str]] = {}
        for leader_id, resolved in candidate_members.items():
            if leader_id in owner:
                continue
            owned = [member_id for member_id in resolved if owner.get(member_id) == leader_id]
            if owned:
                members[leader_id] = [leader_id, *owned]
        reverse: dict[str, str] = {
            member_id: leader_id
            for leader_id, group in members.items()
            for member_id in group
            if member_id != leader_id
        }
        role: dict[str, NativeGroupRole] = {}
        for player_id in registered:
            if player_id in members:
                role[player_id] = NativeGroupRole.LEADER
            elif player_id in reverse:
                role[player_id] = NativeGroupRole.FOLLOWER
            elif player_id in self._self_follower:
                # following a leader MA has not discovered: a follower with no known
                # leader (leader_of stays None), still suppressed and not groupable.
                role[player_id] = NativeGroupRole.FOLLOWER
            else:
                role[player_id] = NativeGroupRole.STANDALONE

        changed = [
            registered[player_id]
            for player_id in registered
            if self._role.get(player_id, NativeGroupRole.STANDALONE) != role[player_id]
            or self._members.get(player_id, []) != members.get(player_id, [])
            or self._reverse.get(player_id) != reverse.get(player_id)
        ]
        # atomic swap: readers between awaits always see one consistent snapshot
        self._members, self._reverse, self._role = members, reverse, role
        for player in changed:
            player.on_native_group_update()

    def _require_member(self, player_id: str) -> NativePlayer:
        """
        Return the registered native player for a grouping target.

        :param player_id: The member id supplied to the grouping command.
        """
        member = self._mass.players.get_player(player_id)
        if getattr(member, "native_backend", None) not in _NATIVE_BACKENDS:
            raise PlayerCommandFailed(f"Cannot group unknown or unsupported player {player_id}")
        return cast("NativePlayer", member)

    async def _join(self, leader: NativePlayer, member: NativePlayer) -> None:
        """Join a member to a leader over the correct backend path and verify it."""
        client = member.make_command_client()
        if leader.native_backend == BACKEND_OFFICIAL and member.native_backend == BACKEND_OFFICIAL:
            leader_udn = cast("WiimPlayer", leader).native_device_udn
            member_udn = cast("WiimPlayer", member).native_device_udn
            try:
                await self._provider.wiim_controller.async_join_group(leader_udn, [member_udn])
            except WiimException as err:
                raise PlayerCommandFailed(f"Failed to group {member.player_id}: {err}") from err
        elif leader.native_backend == BACKEND_GENERIC and member.native_backend == BACKEND_GENERIC:
            try:
                await cast("LinkPlayPlayer", member).native_pywiim.join_group(
                    cast("LinkPlayPlayer", leader).native_pywiim
                )
            except WiiMError as err:
                raise PlayerCommandFailed(f"Failed to group {member.player_id}: {err}") from err
        else:
            if not (leader_ip := leader.native_ip):
                raise PlayerCommandFailed(
                    f"Cannot group {member.player_id}: leader address unknown"
                )
            # pass the leader's device info so pywiim selects the right join mode
            # (router-based for modern devices, Wi-Fi Direct for legacy masters)
            leader_info = await self._leader_device_info(leader)
            try:
                await client.join_slave(leader_ip, master_device_info=leader_info)
            except WiiMError as err:
                raise PlayerCommandFailed(f"Failed to group {member.player_id}: {err}") from err
        await self._verify_membership(client, leader, member, joined=True)

    async def _leave(self, leader: NativePlayer, member: NativePlayer) -> None:
        """Remove a member from a leader over the correct backend path and verify it."""
        client = member.make_command_client()
        info = await self._read_group_info(client, member)
        if info.role != "slave":
            # already solo / not grouped: nothing to detach (idempotent success)
            return
        if not await self._live_leader_matches(info, leader, member):
            # the device is live-grouped under a different leader than the one that
            # issued the command; never detach another leader's follower on stale data.
            raise PlayerCommandFailed(
                f"{member.player_id} is grouped under a different leader; refusing to detach"
            )
        if leader.native_backend == BACKEND_OFFICIAL and member.native_backend == BACKEND_OFFICIAL:
            await self._official_detach(client, leader, member)
        elif leader.native_backend == BACKEND_GENERIC and member.native_backend == BACKEND_GENERIC:
            try:
                await cast("LinkPlayPlayer", member).native_pywiim.leave_group()
            except WiiMError as err:
                raise PlayerCommandFailed(f"Failed to ungroup {member.player_id}: {err}") from err
        else:
            try:
                await client.leave_group()
            except WiiMError as err:
                raise PlayerCommandFailed(f"Failed to ungroup {member.player_id}: {err}") from err
        await self._verify_membership(client, leader, member, joined=False)

    async def _official_detach(
        self, client: WiiMClient, leader: NativePlayer, member: NativePlayer
    ) -> None:
        """Ungroup an official follower via the SDK, falling back to a low-level leave."""
        member_udn = cast("WiimPlayer", member).native_device_udn
        try:
            await self._provider.wiim_controller.async_ungroup_device(member_udn)
        except WiimException as err:
            raise PlayerCommandFailed(f"Failed to ungroup {member.player_id}: {err}") from err
        # the SDK ungroups from its own managed cache and can silently no-op on a
        # recovered/external group; if the follower is still live-grouped under this
        # leader, issue the real low-level follower leave (as the mixed path does).
        info = await self._read_group_info(client, member)
        if info.role == "slave" and await self._live_leader_matches(info, leader, member):
            try:
                await client.leave_group()
            except WiiMError as err:
                raise PlayerCommandFailed(f"Failed to ungroup {member.player_id}: {err}") from err

    async def _verify_membership(
        self, client: WiiMClient, leader: NativePlayer, member: NativePlayer, *, joined: bool
    ) -> None:
        """
        Confirm a grouping op took effect against the follower's live group state.

        A device accepts a grouping command before its role has propagated, so the
        live role is polled until it matches (or a bounded timeout elapses). A role
        of ``slave`` alone is not enough: the follower must belong to the leader the
        command targeted, so a device already grouped elsewhere never counts as a
        successful join and is never reported as removed by mistake.

        :param client: The member's command client.
        :param leader: The leader the command targeted.
        :param member: The player whose membership was expected to change.
        :param joined: Whether the member was expected to join (True) or leave.
        """
        deadline = time.monotonic() + VERIFY_MAX_WAIT
        while True:
            info = await self._read_group_info(client, member)
            under_leader = info.role == "slave" and await self._live_leader_matches(
                info, leader, member
            )
            if under_leader == joined:
                return
            if time.monotonic() >= deadline:
                break
            await asyncio.sleep(VERIFY_POLL_INTERVAL)
        verb = "join" if joined else "leave"
        raise PlayerCommandFailed(
            f"{member.player_id} did not {verb} the group led by {leader.player_id}"
        )

    async def _leader_device_info(self, leader: NativePlayer) -> DeviceInfo | None:
        """
        Read a leader's device info for join-mode selection, best-effort.

        A failed read falls back to router-based grouping (device info None), which
        is correct for modern devices; only legacy Wi-Fi Direct masters need it.

        :param leader: The leader a follower is being joined to.
        """
        try:
            return await leader.make_command_client().get_device_info_model()
        except WiiMError as err:
            self._provider.logger.debug(
                "Could not read device info for leader %s: %s", leader.player_id, err
            )
            return None

    async def _live_leader_matches(
        self, info: DeviceGroupInfo, leader: NativePlayer, member: NativePlayer
    ) -> bool:
        """
        Return whether a follower's live group state points at the given leader.

        Uses the follower-reported master uuid when present; when the firmware omits
        it, force-reads the leader's slave list and checks the member appears in it.

        :param info: The follower's live ``DeviceGroupInfo``.
        :param leader: The leader the membership is expected to point at.
        :param member: The follower being checked.
        """
        if master_uuid := info.master_uuid:
            return (
                match_slave_uuid_to_player_id(master_uuid, (leader.player_id,)) == leader.player_id
            )
        # firmware did not report the master uuid: prove it from the leader's list, but
        # only trust a genuinely fresh read — a retained stale list must not confirm
        # membership, so a failed refresh fails the verification closed.
        if not await self.refresh_leader(leader, force=True):
            raise PlayerCommandFailed(
                f"Could not confirm {member.player_id} is grouped with {leader.player_id}: "
                "no fresh topology available"
            )
        return member.player_id in self.members_of(leader.player_id)

    async def _read_group_info(self, client: WiiMClient, member: NativePlayer) -> DeviceGroupInfo:
        """Read a follower's live group state, raising a typed error on failure."""
        try:
            return await client.get_device_group_info()
        except WiiMError as err:
            raise PlayerCommandFailed(
                f"Could not read group state of {member.player_id}: {err}"
            ) from err
