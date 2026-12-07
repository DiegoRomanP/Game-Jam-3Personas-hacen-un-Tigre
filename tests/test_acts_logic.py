"""Unit tests for the pure state-machine logic of Acts 1, 2, and 3."""

import pytest

from operacion_tigre.game_state import GameState, GameStatus
from operacion_tigre.scenes.act1_pokemon import PokemonBattleLogic
from operacion_tigre.scenes.act2_unibot import UnibotLogic
from operacion_tigre.scenes.act3_duel import DelegateDuelLogic


def test_act1_keiko_battle_victory_and_cooldown():
    gs = GameState()
    gs.start_game()
    battle = PokemonBattleLogic(gs)

    assert not battle.finished
    assert battle.enemy_hp == battle.enemy_max_hp

    # Use heavy Domain move -> triggers cooldown
    res = battle.player_choose_move(2)
    assert res["damage_to_enemy"] > 0
    assert res["damage_to_player"] > 0  # Keiko counterattacks!
    assert battle.domain_cooldown > 0

    # Trying Domain again while on cooldown is rejected without consuming turn
    blocked = battle.player_choose_move(2)
    assert blocked["blocked"] is True

    while not battle.finished:
        if battle.next_enemy_is_super:
            battle.player_choose_move(1)
        elif gs.chamuyo_hp <= 40 and battle.heal_uses < battle.max_heal_uses:
            battle.player_choose_move(3)
        else:
            battle.player_choose_move(2 if battle.domain_cooldown == 0 else 0)

    assert battle.finished
    assert battle.won is True
    assert gs.chamuyo_hp > 0


def test_act1_keiko_counterattack_can_defeat_reckless_player():
    """Verifies real loss condition when player ignores Keiko's counterattacks."""
    gs = GameState()
    gs.start_game()
    gs.apply_damage(45)  # start battle weakened
    battle = PokemonBattleLogic(gs)

    # Spam basic attacks without weakening or healing -> Keiko knocks HP to 0
    for _ in range(5):
        if battle.finished:
            break
        battle.player_choose_move(0)

    assert battle.finished
    assert battle.won is False
    assert gs.chamuyo_hp == 0
    assert gs.status == GameStatus.DEFEAT


def test_act1_inka_kola_heals_player_and_respects_uses():
    gs = GameState()
    gs.start_game()
    gs.apply_damage(50)
    battle = PokemonBattleLogic(gs)

    before = gs.chamuyo_hp
    battle.player_choose_move(3)  # Inka Kola (+25, then enemy attacks)
    assert battle.heal_uses == 1
    assert gs.chamuyo_hp >= before  # net positive or equal even after hit


def test_act2_unibot_prompt_and_render_arcade_flow():
    gs = GameState()
    gs.start_game()
    unibot = UnibotLogic(gs)

    assert unibot.phase == "PROMPT"
    # Wrong answer damages player HP and stays on same slot
    hp_before = gs.chamuyo_hp
    wrong = unibot.choose_prompt_option((unibot.rounds[0]["correct_index"] + 1) % 3)
    assert wrong["correct"] is False
    assert gs.chamuyo_hp < hp_before
    assert unibot.prompt_step == 0

    # Pick the 3 correct viral prompt parts
    for step in range(3):
        correct_idx = unibot.rounds[step]["correct_index"]
        out = unibot.choose_prompt_option(correct_idx)
        assert out["correct"] is True

    assert unibot.phase == "RENDER"

    # Simulate surviving until 100% progress
    for _ in range(600):
        target = max(unibot.drones, key=lambda d: d.y, default=None)
        aim = 0.0 if target is None else max(-1.0, min(1.0, (target.x - unibot.turret_x) * 12))
        unibot.update(0.05, move_dir=aim, fire=True)
        if unibot.finished:
            break

    assert unibot.finished
    assert unibot.won is True


def test_act3_delegate_duel_three_protests_win():
    gs = GameState()
    gs.start_game()
    gs.complete_tiger(0)
    gs.complete_tiger(1)
    duel = DelegateDuelLogic(gs)

    assert duel.step == 0
    # Wrong option damages HP and does not advance
    hp0 = gs.chamuyo_hp
    wrong_idx = (duel.rounds[0]["correct_index"] + 1) % 3
    r_bad = duel.present_evidence(wrong_idx)
    assert r_bad["correct"] is False
    assert gs.chamuyo_hp < hp0
    assert duel.step == 0

    # Present all 3 correct proofs
    for i in range(3):
        ok = duel.present_evidence(duel.rounds[i]["correct_index"])
        assert ok["correct"] is True

    assert duel.finished
    assert duel.won is True


def test_act3_timeout_on_objection_penalizes_hp():
    gs = GameState()
    gs.start_game()
    duel = DelegateDuelLogic(gs)
    hp0 = gs.chamuyo_hp
    duel.update(duel.OBJECTION_TIME + 0.5)
    assert gs.chamuyo_hp < hp0
    assert gs.status == GameStatus.PLAYING


def test_act1_keiko_enrages_once_and_shuffles_attacks_per_run():
    import random

    orders = set()
    for seed in range(6):
        gs = GameState(rng=random.Random(seed))
        gs.start_game()
        battle = PokemonBattleLogic(gs)
        orders.add(tuple(battle._peek_attack() for _ in range(1)))
        battle.player_choose_move(2)
        battle.player_choose_move(0)
        battle.player_choose_move(0)
        assert battle.enraged
    assert len(orders) > 1


def test_rounds_are_shuffled_but_keep_the_correct_answer():
    import random

    from operacion_tigre.game_state import shuffled_round

    spec = {"options": ("a", "b", "c"), "correct_index": 1}
    for seed in range(10):
        r = shuffled_round(spec, random.Random(seed))
        assert r["options"][r["correct_index"]] == "b"
