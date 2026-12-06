"""
RAM address mappings for Pokémon Red (GameBoy International release).
Provides direct inspection of WRAM and HRAM locations via PyBoy.
"""
import os
import json

MAP_DATA_PATH = os.path.join(os.path.dirname(__file__), "map_data.json")

_MAP_REGIONS = {}
if os.path.exists(MAP_DATA_PATH):
    with open(MAP_DATA_PATH, "r") as f:
        data = json.load(f)
        for region in data.get("regions", []):
            _MAP_REGIONS[int(region["id"])] = {
                "name": region["name"],
                "origin": region["coordinates"],  # [X, Y]
                "tileSize": region["tileSize"],
            }

# ============================================================================
# WRAM ADDRESS MAP
# ============================================================================

# --- Player & Navigation ---
RAM_PLAYER_X_BLOCK = 0xD362    # Player X tile block position
RAM_PLAYER_Y_BLOCK = 0xD361    # Player Y tile block position
RAM_MAP_NUMBER = 0xD35E        # Current Map ID
RAM_MAP_TILESET = 0xD367       # Current Map Tileset ID
RAM_BADGES = 0xD356            # Unlocked Gym Badges (Bitmask)
RAM_MONEY_BYTES = [0xD347, 0xD348, 0xD349]  # 3-byte BCD Money

# --- Party Data ---
RAM_PARTY_COUNT = 0xD163       # Number of Pokémon in party (1-6)
RAM_PARTY_SPECIES = 0xD164     # Array of species IDs (D164 - D169)

# Base address for Pokémon 1 in party (Offset between party mons = 0x2C / 44 bytes)
RAM_PARTY_MON_1_BASE = 0xD16B
PARTY_MON_SIZE = 0x2C

# Offsets relative to a mon's base address
OFFSET_HP_CURR = 0x01          # 2 bytes (Big Endian)
OFFSET_STATUS = 0x04           # 1 byte bitmask (Sleep, Poison, Burn, Freeze, Paralyze)
OFFSET_TYPES = [0x05, 0x06]    # Type 1 and Type 2
OFFSET_MOVES = [0x08, 0x09, 0x0A, 0x0B]  # 4 Move IDs
OFFSET_LEVEL = 0x21            # Actual Level byte
OFFSET_HP_MAX = 0x22           # 2 bytes (Big Endian)

# --- Battle State ---
RAM_BATTLE_TYPE = 0xD057       # Type of battle
RAM_BATTLE_TURN = 0xFFF3       # HRAM: 0 = Player turn, 1 = Opponent turn
RAM_ENEMY_MON_SPECIES = 0xCFD8 # Enemy internal species ID
RAM_ENEMY_MON_HP = 0xCFE6      # 2 bytes
RAM_ENEMY_MON_STATUS = 0xCFE9  # Bitmask (Bit 6: Paralyzed, Bit 5: Frozen, etc.)

# Battle Status Flags (Player)
RAM_PLAYER_BATTLE_STATUS_1 = 0xD062
RAM_PLAYER_BATTLE_STATUS_2 = 0xD063
RAM_PLAYER_BATTLE_STATUS_3 = 0xD064

# --- Menu & Input ---
RAM_MENU_CURSOR_Y = 0xCC24     # Menu Y cursor position
RAM_MENU_CURSOR_X = 0xCC25     # Menu X cursor position
RAM_SELECTED_MENU_ITEM = 0xCC26  # Selected index
RAM_JOYPAD_HELD = 0xFFB4       # Currently held joypad buttons (HRAM)

# --- Event Progression Flags ---
RAM_EVENT_FLAGS_START = 0xD5A6
RAM_EVENT_FLAGS_END = 0xD5C5
RAM_GOT_TOWN_MAP = 0xD5F3
RAM_OAK_PARCEL_FLAG = 0xD60D

# --- Static Encounter Flags ---
RAM_GOT_LAPRAS = 0xD72E
RAM_GOT_ARTICUNO = 0xD782
RAM_GOT_ZAPDOS = 0xD7D4
RAM_GOT_MOLTRES = 0xD7EE

# --- Gym Leader Defeated Flags ---
RAM_GYM_BROCK_DEFEATED = 0xD755
RAM_GYM_MISTY_DEFEATED = 0xD75E
RAM_GYM_SURGE_DEFEATED = 0xD773
RAM_GYM_ERIKA_DEFEATED = 0xD77C
RAM_GYM_KOGA_DEFEATED = 0xD792
RAM_GYM_SABRINA_DEFEATED = 0xD7B3
RAM_GYM_BLAINE_DEFEATED = 0xD79A
RAM_GYM_GIOVANNI_DEFEATED = 0xD751


# ============================================================================
# HELPER FUNCTIONS FOR AGENT ENVIRONMENT & METRIC WRAPPERS
# ============================================================================

def read_short_be(pyboy, addr: int) -> int:
    """Reads a 2-byte Big-Endian integer from memory."""
    high = pyboy.get_memory_value(addr)
    low = pyboy.get_memory_value(addr + 1)
    return (high << 8) | low


def get_global_player_coords(pyboy):
    """
    Returns (global_x, global_y, map_id, map_name) translated via map_data.json.
    """
    local_x = pyboy.get_memory_value(RAM_PLAYER_X_BLOCK)
    local_y = pyboy.get_memory_value(RAM_PLAYER_Y_BLOCK)
    map_id = pyboy.get_memory_value(RAM_MAP_NUMBER)

    map_info = _MAP_REGIONS.get(map_id, {
        "name": f"Unknown ({map_id})",
        "origin": [0, 0],
    })

    origin_x, origin_y = map_info["origin"]
    global_x = origin_x + local_x
    global_y = origin_y + local_y

    return global_x, global_y, map_id, map_info["name"]


def get_badge_count(pyboy) -> int:
    """
    Parses the gym badge bitmask at 0xD356 and returns total earned badges.
    """
    badge_byte = pyboy.get_memory_value(RAM_BADGES)
    return bin(badge_byte).count('1')


def get_party_summary(pyboy) -> dict:
    """
    Extracts structured status data for all active party Pokémon.
    """
    party_count = min(6, pyboy.get_memory_value(RAM_PARTY_COUNT))
    party_data = []

    for i in range(party_count):
        base_addr = RAM_PARTY_MON_1_BASE + (i * PARTY_MON_SIZE)
        curr_hp = read_short_be(pyboy, base_addr + OFFSET_HP_CURR)
        max_hp = read_short_be(pyboy, base_addr + OFFSET_HP_MAX)
        level = pyboy.get_memory_value(base_addr + OFFSET_LEVEL)
        status = pyboy.get_memory_value(base_addr + OFFSET_STATUS)

        party_data.append({
            "slot": i + 1,
            "level": level,
            "curr_hp": curr_hp,
            "max_hp": max_hp,
            "fainted": curr_hp == 0,
            "status_code": status,
        })

    return {
        "count": party_count,
        "party": party_data,
    }


def is_in_battle(pyboy) -> bool:
    """
    Returns True if the player is currently engaged in a battle sequence.
    """
    battle_type = pyboy.get_memory_value(RAM_BATTLE_TYPE)
    return battle_type != 0


def get_event_milestone_flags(pyboy) -> dict:
    """
    Checks key event flags in WRAM to track progression milestones.
    """
    return {
        "has_oak_parcel": pyboy.get_memory_value(RAM_OAK_PARCEL_FLAG) != 0,
        "brock_defeated": pyboy.get_memory_value(RAM_GYM_BROCK_DEFEATED) != 0,
        "misty_defeated": pyboy.get_memory_value(RAM_GYM_MISTY_DEFEATED) != 0,
        "surge_defeated": pyboy.get_memory_value(RAM_GYM_SURGE_DEFEATED) != 0,
    }