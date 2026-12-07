"""Tests for core GameState rules (5-minute timer, Chamuyo HP, 3 Tigers win/loss)."""

import pytest

from operacion_tigre.game_state import (
    MAX_DURATION_SECONDS,
    MAX_HP,
    DefeatReason,
    GameState,
    GameStatus,
)


def test_initial_state_starts_on_title_with_five_minutes_and_full_hp():
    state = GameState()
    assert state.status == GameStatus.TITLE
    assert state.time_remaining == pytest.approx(MAX_DURATION_SECONDS)
    assert MAX_DURATION_SECONDS == 300.0
    assert state.chamuyo_hp == MAX_HP
    assert state.tigers == [False, False, False]
    assert state.tigers_collected == 0
    assert state.active_act_index == 0
    assert state.defeat_reason is None


def test_start_and_timer_expiration_causes_timeout_defeat():
    state = GameState()
    state.start_game()
    assert state.status == GameStatus.PLAYING

    state.tick(120.0)
    assert state.time_remaining == pytest.approx(180.0)
    assert state.status == GameStatus.PLAYING

    state.tick(200.0)
    assert state.time_remaining == 0.0
    assert state.status == GameStatus.DEFEAT
    assert state.defeat_reason == DefeatReason.TIMEOUT


def test_damage_clamps_to_zero_and_triggers_hp_defeat():
    state = GameState()
    state.start_game()
    state.apply_damage(35)
    assert state.chamuyo_hp == 65
    assert state.status == GameStatus.PLAYING

    state.heal(20)
    assert state.chamuyo_hp == 85

    state.heal(50)
    assert state.chamuyo_hp == MAX_HP

    state.apply_damage(999)
    assert state.chamuyo_hp == 0
    assert state.status == GameStatus.DEFEAT
    assert state.defeat_reason == DefeatReason.ZERO_HP


def test_collecting_all_three_tigers_triggers_victory():
    state = GameState()
    state.start_game()

    state.complete_tiger(0)
    assert state.tigers == [True, False, False]
    assert state.active_act_index == 1
    assert state.status == GameStatus.PLAYING

    state.complete_tiger(1)
    assert state.tigers == [True, True, False]
    assert state.active_act_index == 2
    assert state.status == GameStatus.PLAYING

    state.complete_tiger(2)
    assert state.tigers == [True, True, True]
    assert state.tigers_collected == 3
    assert state.status == GameStatus.VICTORY
    assert state.defeat_reason is None

    # Timer no longer causes defeat once victory is achieved
    state.tick(500.0)
    assert state.status == GameStatus.VICTORY


def test_invalid_tiger_index_rejected_without_mutating_state():
    state = GameState()
    state.start_game()
    with pytest.raises(ValueError):
        state.complete_tiger(3)
    with pytest.raises(ValueError):
        state.complete_tiger(-1)
    assert state.tigers == [False, False, False]
    assert state.status == GameStatus.PLAYING


def test_reset_restores_fresh_playing_state():
    state = GameState()
    state.start_game()
    state.apply_damage(40)
    state.complete_tiger(0)
    state.tick(50.0)

    state.reset(start_immediately=True)
    assert state.status == GameStatus.PLAYING
    assert state.time_remaining == pytest.approx(300.0)
    assert state.chamuyo_hp == MAX_HP
    assert state.tigers == [False, False, False]
    assert state.defeat_reason is None


def test_hub_cooling_drains_hp_and_tigers_restore_it():
    from operacion_tigre.game_state import HUB_COOLING_PER_SECOND, TIGER_REWARD_HP

    gs = GameState()
    gs.start_game()
    gs.cool_rumor(10.0)
    assert gs.chamuyo_hp == MAX_HP - int(10.0 * HUB_COOLING_PER_SECOND)
    hp = gs.chamuyo_hp
    gs.complete_tiger(0)
    assert gs.chamuyo_hp == min(MAX_HP, hp + TIGER_REWARD_HP)
