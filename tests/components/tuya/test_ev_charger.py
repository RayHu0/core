"""Test EV charger requests and reported state through Home Assistant."""

import json
from unittest.mock import call, patch

import pytest
from pytest_homeassistant.common import MockConfigEntry, snapshot_platform
from requests.exceptions import ConnectionError as RequestsConnectionError
from syrupy.assertion import SnapshotAssertion
from tuya_sharing import CustomerDevice, Manager
from tuya_sharing.exceptions import ApiRequestException

from homeassistant.components.switch import DOMAIN as SWITCH_DOMAIN
from homeassistant.components.tuya.const import DOMAIN
from homeassistant.const import (
    ATTR_ENTITY_ID,
    STATE_UNAVAILABLE,
    STATE_UNKNOWN,
    Platform,
)
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_registry as er

from . import TuyaNotificationHelper, create_device, initialize_entry


@pytest.fixture
def mock_device_code() -> str:
    """Load the captured charger specification."""
    return "qccdz_tpxwc9j5cmqnv5cm"


def lookup(
    registry: er.EntityRegistry, device: CustomerDevice, platform: Platform, key: str
) -> str:
    """Find an entity by its device-specific unique ID."""
    result = registry.async_get_entity_id(platform, DOMAIN, f"tuya.{device.id}{key}")
    assert result is not None
    return result


@pytest.mark.parametrize(
    "platform",
    [
        Platform.BINARY_SENSOR,
        Platform.SWITCH,
    ],
)
async def test_initial_snapshot(
    hass: HomeAssistant,
    mock_manager: Manager,
    mock_config_entry: MockConfigEntry,
    mock_device: CustomerDevice,
    entity_registry: er.EntityRegistry,
    snapshot: SnapshotAssertion,
    platform: Platform,
) -> None:
    """Snapshot entity metadata and reported values."""
    with patch("homeassistant.components.tuya.PLATFORMS", [platform]):
        await initialize_entry(hass, mock_manager, mock_config_entry, mock_device)
    await snapshot_platform(hass, entity_registry, snapshot, mock_config_entry.entry_id)


async def test_measurements_are_independent(
    hass: HomeAssistant,
    mock_manager: Manager,
    mock_config_entry: MockConfigEntry,
    mock_device: CustomerDevice,
    notification_helper: TuyaNotificationHelper,
    entity_registry: er.EntityRegistry,
) -> None:
    """Read actual measurements with each DP's own unit and scale."""
    await initialize_entry(hass, mock_manager, mock_config_entry, mock_device)
    await notification_helper.async_send_device_update(
        mock_device,
        {
            "charge_power": 3,
            "charge_voltage": 240,
            "charge_current": 12,
            "temp_current": 35,
            "charge_energy_once": 125,
        },
    )
    observed = {
        code: float(
            hass.states.get(
                lookup(entity_registry, mock_device, Platform.SENSOR, code)
            ).state
        )
        for code in (
            "charge_power",
            "cur_voltage",
            "cur_current",
            "temp_current",
            "charge_energy_once",
        )
    }
    assert observed == {
        "charge_power": 3,
        "cur_voltage": 240,
        "cur_current": 12,
        "temp_current": 35,
        "charge_energy_once": 1.25,
    }
    await notification_helper.async_send_device_update(
        mock_device, {"charge_energy_once": 150}
    )
    energy = lookup(entity_registry, mock_device, Platform.SENSOR, "charge_energy_once")
    assert float(hass.states.get(energy).state) == 1.5
    mock_manager.send_commands.assert_not_called()


async def test_charger_measurement_identity(
    hass: HomeAssistant,
    mock_manager: Manager,
    mock_config_entry: MockConfigEntry,
    entity_registry: er.EntityRegistry,
) -> None:
    """Both charger layouts expose one main reading with the existing key."""
    target = await create_device(hass, "qccdz_tpxwc9j5cmqnv5cm")
    legacy = await create_device(hass, "qccdz_tj9l3ghsjnbdjom6")
    # Give the other phases different values to catch an incorrect source selection.
    target.status.update({"cur_current_2": 1700, "voltage_current_2": 2380})
    await initialize_entry(hass, mock_manager, mock_config_entry, [legacy, target])
    for device, current, voltage in ((legacy, 15.3, 410), (target, 9, 230)):
        for key, value, unit in (
            ("cur_current", current, "A"),
            ("cur_voltage", voltage, "V"),
        ):
            state = hass.states.get(
                lookup(entity_registry, device, Platform.SENSOR, key)
            )
            assert state is not None
            assert float(state.state) == value
            assert state.attributes["unit_of_measurement"] == unit
        for unused in ("charge_current", "charge_voltage"):
            assert (
                entity_registry.async_get_entity_id(
                    Platform.SENSOR, DOMAIN, f"tuya.{device.id}{unused}"
                )
                is None
            )


async def test_fault_summary_and_partial_clear(
    hass: HomeAssistant,
    mock_manager: Manager,
    mock_config_entry: MockConfigEntry,
    mock_device: CustomerDevice,
    notification_helper: TuyaNotificationHelper,
    entity_registry: er.EntityRegistry,
) -> None:
    """One entity retains simultaneous reasons, partial clears and unknown bits."""
    await initialize_entry(hass, mock_manager, mock_config_entry, mock_device)
    fault = lookup(
        entity_registry, mock_device, Platform.BINARY_SENSOR, "charger_fault"
    )
    await notification_helper.async_send_device_update(
        mock_device, {"fault": (1 << 1) | (1 << 13)}
    )
    state = hass.states.get(fault)
    assert state.state == "on"
    assert state.attributes["active_flags"] == ["ov2_cr_fault", "adhesion_fault"]
    assert "raw_value" not in state.attributes
    assert state.attributes["unknown_bits"] == []
    await notification_helper.async_send_device_update(mock_device, {"fault": 1 << 13})
    assert hass.states.get(fault).attributes["active_flags"] == ["adhesion_fault"]
    await notification_helper.async_send_device_update(mock_device, {"fault": 0})
    assert hass.states.get(fault).state == "off"
    assert hass.states.get(fault).attributes["active_flags"] == []
    await notification_helper.async_send_device_update(
        mock_device, {"fault": (1 << 20) | 1}
    )
    assert hass.states.get(fault).state == "on"
    assert hass.states.get(fault).attributes["active_flags"] == ["ov_cr"]
    assert hass.states.get(fault).attributes["unknown_bits"] == [20]
    mock_manager.send_commands.assert_not_called()


@pytest.mark.parametrize("value", [None, -1, True, "invalid"])
async def test_invalid_fault_is_unknown(
    hass: HomeAssistant,
    mock_manager: Manager,
    mock_config_entry: MockConfigEntry,
    mock_device: CustomerDevice,
    notification_helper: TuyaNotificationHelper,
    entity_registry: er.EntityRegistry,
    value: int | bool | str | None,
) -> None:
    """Invalid input cannot be interpreted as no fault or all faults."""
    await initialize_entry(hass, mock_manager, mock_config_entry, mock_device)
    fault = lookup(
        entity_registry, mock_device, Platform.BINARY_SENSOR, "charger_fault"
    )
    await notification_helper.async_send_device_update(mock_device, {"fault": value})
    state = hass.states.get(fault)
    assert state.state == STATE_UNKNOWN
    assert state.attributes["active_flags"] is None
    assert state.attributes["unknown_bits"] is None


async def test_manual_lifecycle(
    hass: HomeAssistant,
    mock_manager: Manager,
    mock_config_entry: MockConfigEntry,
    mock_device: CustomerDevice,
    notification_helper: TuyaNotificationHelper,
    entity_registry: er.EntityRegistry,
) -> None:
    """Request confirmation and actual charging remain separate throughout a session."""
    await initialize_entry(hass, mock_manager, mock_config_entry, mock_device)
    switch = lookup(entity_registry, mock_device, Platform.SWITCH, "charge_discharge")
    actual = lookup(entity_registry, mock_device, Platform.SENSOR, "evse_state")
    connected = lookup(
        entity_registry, mock_device, Platform.BINARY_SENSOR, "charger_connected"
    )
    energy = lookup(entity_registry, mock_device, Platform.SENSOR, "charge_energy_once")
    await notification_helper.async_send_device_update(
        mock_device,
        {
            "connection_state": "controlpi_9v",
            "evse_state": "plugged_in_no_demand",
        },
    )
    assert hass.states.get(connected).state == "on"
    await hass.services.async_call(
        SWITCH_DOMAIN, "turn_on", {ATTR_ENTITY_ID: switch}, blocking=True
    )
    mock_manager.send_commands.assert_called_once_with(
        mock_device.id, [{"code": "charge_discharge", "value": "charge"}]
    )
    assert hass.states.get(switch).state == "off"
    await notification_helper.async_send_device_update(
        mock_device, {"charge_discharge": "charge"}
    )
    assert hass.states.get(switch).state == "on"
    assert hass.states.get(actual).state == "plugged_in_no_demand"
    await notification_helper.async_send_device_update(
        mock_device,
        {
            "evse_state": "plugged_in_charging",
            "connection_state": "controlpi_6v",
            "charge_power": 2,
            "charge_current": 9,
            "charge_energy_once": 8,
        },
    )
    assert hass.states.get(switch).state == "on"
    assert hass.states.get(actual).state == "plugged_in_charging"
    assert float(hass.states.get(energy).state) == 0.08
    await hass.services.async_call(
        SWITCH_DOMAIN, "turn_off", {ATTR_ENTITY_ID: switch}, blocking=True
    )
    mock_manager.send_commands.assert_called_with(
        mock_device.id, [{"code": "charge_discharge", "value": "disabled"}]
    )
    assert hass.states.get(switch).state == "on"
    await notification_helper.async_send_device_update(
        mock_device, {"charge_discharge": "disabled"}
    )
    assert hass.states.get(switch).state == "off"
    assert hass.states.get(actual).state == "plugged_in_charging"
    await notification_helper.async_send_device_update(
        mock_device, {"evse_state": "session_ending"}
    )
    assert hass.states.get(switch).state == "off"
    assert hass.states.get(actual).state == "session_ending"
    await notification_helper.async_send_device_update(
        mock_device,
        {
            "evse_state": "plugged_in_no_demand",
            "charge_power": 0,
            "charge_current": 0,
            "charge_energy_once": 11,
        },
    )
    assert hass.states.get(connected).state == "on"
    assert float(hass.states.get(energy).state) == 0.11
    assert mock_manager.send_commands.call_args_list == [
        call(mock_device.id, [{"code": "charge_discharge", "value": "charge"}]),
        call(mock_device.id, [{"code": "charge_discharge", "value": "disabled"}]),
    ]


async def test_connection_fault_and_availability(
    hass: HomeAssistant,
    mock_manager: Manager,
    mock_config_entry: MockConfigEntry,
    mock_device: CustomerDevice,
    notification_helper: TuyaNotificationHelper,
    entity_registry: er.EntityRegistry,
) -> None:
    """Connection errors are unknown, and offline is distinct from zero."""
    await initialize_entry(hass, mock_manager, mock_config_entry, mock_device)
    connected = lookup(
        entity_registry, mock_device, Platform.BINARY_SENSOR, "charger_connected"
    )
    switch = lookup(entity_registry, mock_device, Platform.SWITCH, "charge_discharge")
    power = lookup(entity_registry, mock_device, Platform.SENSOR, "charge_power")
    await notification_helper.async_send_device_update(
        mock_device, {"connection_state": "controlpi_error", "charge_power": 0}
    )
    assert hass.states.get(connected).state == STATE_UNKNOWN
    fault = lookup(
        entity_registry, mock_device, Platform.BINARY_SENSOR, "charger_fault"
    )
    assert hass.states.get(fault).state == "off"
    await notification_helper.async_send_device_update(
        mock_device, {"connection_state": None}
    )
    assert hass.states.get(connected).state == STATE_UNKNOWN
    assert float(hass.states.get(power).state) == 0
    assert hass.states.get(switch).state == "off"
    await notification_helper.async_mock_offline(mock_device)
    assert hass.states.get(switch).state == STATE_UNAVAILABLE
    assert hass.states.get(power).state == STATE_UNAVAILABLE
    await notification_helper.async_mock_online(mock_device)
    assert float(hass.states.get(power).state) == 0
    await notification_helper.async_send_device_update(
        mock_device, {"charge_power": None}
    )
    assert hass.states.get(power).state == STATE_UNKNOWN


async def test_status_only_does_not_create_charging_switch(
    hass: HomeAssistant,
    mock_manager: Manager,
    mock_config_entry: MockConfigEntry,
    mock_device: CustomerDevice,
    entity_registry: er.EntityRegistry,
) -> None:
    """Status metadata must not manufacture unsupported controls."""
    mock_device.function = {}
    await initialize_entry(hass, mock_manager, mock_config_entry, mock_device)
    assert not hass.states.async_all(Platform.SWITCH)
    assert (
        hass.states.get(
            lookup(entity_registry, mock_device, Platform.SENSOR, "evse_state")
        )
        is not None
    )


@pytest.mark.parametrize(
    ("actual_state", "fault_value"),
    [
        ("plugged_in_demand", 0),
        ("plugged_in_no_demand", 0),
        ("session_ending", 0),
        ("fault", 1 << 9),
    ],
)
async def test_toggle_cancels_a_request_without_actual_charging(
    hass: HomeAssistant,
    mock_manager: Manager,
    mock_config_entry: MockConfigEntry,
    mock_device: CustomerDevice,
    notification_helper: TuyaNotificationHelper,
    entity_registry: er.EntityRegistry,
    actual_state: str,
    fault_value: int,
) -> None:
    """An ordinary switch toggle must stop a pending request, not start it again."""
    mock_device.status.update(
        {"charge_discharge": "charge", "evse_state": actual_state, "fault": fault_value}
    )
    await initialize_entry(hass, mock_manager, mock_config_entry, mock_device)
    switch = lookup(entity_registry, mock_device, Platform.SWITCH, "charge_discharge")
    actual = lookup(entity_registry, mock_device, Platform.SENSOR, "evse_state")
    assert hass.states.get(switch).state == "on"
    assert hass.states.get(actual).state == actual_state
    await hass.services.async_call(
        SWITCH_DOMAIN, "toggle", {ATTR_ENTITY_ID: switch}, blocking=True
    )
    mock_manager.send_commands.assert_called_once_with(
        mock_device.id, [{"code": "charge_discharge", "value": "disabled"}]
    )
    assert hass.states.get(switch).state == "on"
    await notification_helper.async_send_device_update(
        mock_device, {"charge_discharge": "disabled"}
    )
    assert hass.states.get(switch).state == "off"
    assert hass.states.get(actual).state == actual_state


@pytest.mark.parametrize("reported_request", ["discharge", None, "invalid"])
async def test_unsupported_or_missing_request_is_not_disabled(
    hass: HomeAssistant,
    mock_manager: Manager,
    mock_config_entry: MockConfigEntry,
    mock_device: CustomerDevice,
    notification_helper: TuyaNotificationHelper,
    entity_registry: er.EntityRegistry,
    reported_request: str | None,
) -> None:
    """Only an explicit disabled report confirms the off state of this control."""
    await initialize_entry(hass, mock_manager, mock_config_entry, mock_device)
    switch = lookup(entity_registry, mock_device, Platform.SWITCH, "charge_discharge")
    actual = lookup(entity_registry, mock_device, Platform.SENSOR, "evse_state")
    await notification_helper.async_send_device_update(
        mock_device,
        {
            "charge_discharge": reported_request,
            "evse_state": "plugged_in_discharging",
        },
    )
    assert hass.states.get(switch).state == STATE_UNKNOWN
    assert hass.states.get(actual).state == "plugged_in_discharging"
    mock_manager.send_commands.assert_not_called()


@pytest.mark.parametrize(
    ("reported_request", "actual_state", "service", "command"),
    [
        ("disabled", "plugged_in_no_demand", "turn_on", "charge"),
        ("charge", "plugged_in_charging", "turn_off", "disabled"),
    ],
)
@pytest.mark.parametrize(
    ("error", "translation_key"),
    [
        pytest.param(
            ApiRequestException(
                error_code="2008", error_message="Command not supported"
            ),
            "command_not_accepted",
            id="cloud-rejection",
        ),
        pytest.param(
            RequestsConnectionError("Connection failed"),
            "send_command_failed",
            id="connection-failure",
        ),
    ],
)
async def test_failed_operation_keeps_reported_states(
    hass: HomeAssistant,
    mock_manager: Manager,
    mock_config_entry: MockConfigEntry,
    mock_device: CustomerDevice,
    entity_registry: er.EntityRegistry,
    reported_request: str,
    actual_state: str,
    service: str,
    command: str,
    error: Exception,
    translation_key: str,
) -> None:
    """Use HA's error feedback without manufacturing a successful request or fault."""
    mock_device.status.update(
        {"charge_discharge": reported_request, "evse_state": actual_state}
    )
    await initialize_entry(hass, mock_manager, mock_config_entry, mock_device)
    switch = lookup(entity_registry, mock_device, Platform.SWITCH, "charge_discharge")
    before = {state.entity_id: state.state for state in hass.states.async_all()}
    mock_manager.send_commands.side_effect = error
    with pytest.raises(HomeAssistantError) as raised:
        await hass.services.async_call(
            SWITCH_DOMAIN, service, {ATTR_ENTITY_ID: switch}, blocking=True
        )
    assert raised.value.translation_key == translation_key
    assert {state.entity_id: state.state for state in hass.states.async_all()} == before
    mock_manager.send_commands.assert_called_once_with(
        mock_device.id, [{"code": "charge_discharge", "value": command}]
    )


@pytest.fixture
async def mock_device(hass: HomeAssistant, mock_device_code: str) -> CustomerDevice:
    """Start behavioral scenarios with an idle device report."""
    device = await create_device(hass, mock_device_code)
    device.status.update(
        {
            "charge_discharge": "disabled",
            "evse_state": "plugged_in_no_demand",
            "connection_state": "controlpi_9v",
            "charge_power": 0,
            "charge_current": 0,
        }
    )
    return device


async def test_device_updates_and_commands_are_isolated(
    hass: HomeAssistant,
    mock_manager: Manager,
    mock_config_entry: MockConfigEntry,
    mock_device: CustomerDevice,
    notification_helper: TuyaNotificationHelper,
    entity_registry: er.EntityRegistry,
) -> None:
    """External reports and service calls affect only the addressed device."""
    other = await create_device(hass, "qccdz_tpxwc9j5cmqnv5cm")
    other.id = "other_charger"
    other.product_id = mock_device.product_id
    other.status.update({"charge_discharge": "disabled", "fault": 0})
    await initialize_entry(hass, mock_manager, mock_config_entry, [mock_device, other])
    other_power = lookup(entity_registry, other, Platform.SENSOR, "charge_power")
    original_power = hass.states.get(other_power).state
    await notification_helper.async_send_device_update(
        mock_device, {"charge_power": 3, "fault": 2}
    )
    assert hass.states.get(other_power).state == original_power
    other_fault = lookup(
        entity_registry, other, Platform.BINARY_SENSOR, "charger_fault"
    )
    assert hass.states.get(other_fault).state == "off"
    switch = lookup(entity_registry, mock_device, Platform.SWITCH, "charge_discharge")
    await hass.services.async_call(
        SWITCH_DOMAIN, "turn_on", {ATTR_ENTITY_ID: switch}, blocking=True
    )
    mock_manager.send_commands.assert_called_once_with(
        mock_device.id, [{"code": "charge_discharge", "value": "charge"}]
    )


async def test_simulated_offline_and_recovery(
    hass: HomeAssistant,
    mock_manager: Manager,
    mock_config_entry: MockConfigEntry,
    mock_device: CustomerDevice,
    notification_helper: TuyaNotificationHelper,
) -> None:
    """SDK offline events make all charger entities unavailable and restore previous readings."""
    await initialize_entry(hass, mock_manager, mock_config_entry, mock_device)
    before = {state.entity_id: state.state for state in hass.states.async_all()}
    await notification_helper.async_mock_offline(mock_device)
    assert {state.state for state in hass.states.async_all()} == {STATE_UNAVAILABLE}
    await notification_helper.async_mock_online(mock_device)
    assert {state.entity_id: state.state for state in hass.states.async_all()} == before
    mock_manager.send_commands.assert_not_called()


@pytest.mark.parametrize(
    ("code", "platform", "key"),
    [
        ("charge_discharge", Platform.SWITCH, "charge_discharge"),
        ("evse_state", Platform.SENSOR, "evse_state"),
        ("connection_state", Platform.BINARY_SENSOR, "charger_connected"),
        ("fault", Platform.BINARY_SENSOR, "charger_fault"),
        ("charge_power", Platform.SENSOR, "charge_power"),
        ("charge_current", Platform.SENSOR, "cur_current"),
        ("charge_voltage", Platform.SENSOR, "cur_voltage"),
        ("temp_current", Platform.SENSOR, "temp_current"),
        ("charge_energy_once", Platform.SENSOR, "charge_energy_once"),
    ],
)
async def test_simulated_missing_value_is_unknown(
    hass: HomeAssistant,
    mock_manager: Manager,
    mock_config_entry: MockConfigEntry,
    mock_device: CustomerDevice,
    entity_registry: er.EntityRegistry,
    notification_helper: TuyaNotificationHelper,
    code: str,
    platform: Platform,
    key: str,
) -> None:
    """Missing one value is unknown, rather than zero, disconnected or offline."""
    await initialize_entry(hass, mock_manager, mock_config_entry, mock_device)
    target = lookup(entity_registry, mock_device, platform, key)
    before = {
        state.entity_id: state.state
        for state in hass.states.async_all()
        if state.entity_id != target
    }
    await notification_helper.async_send_device_update(mock_device, {code: None})
    assert hass.states.get(target).state == STATE_UNKNOWN
    assert {
        state.entity_id: state.state
        for state in hass.states.async_all()
        if state.entity_id != target
    } == before
    mock_manager.send_commands.assert_not_called()


async def test_product_metadata_is_not_shared(
    hass: HomeAssistant,
    mock_manager: Manager,
    mock_config_entry: MockConfigEntry,
    mock_device: CustomerDevice,
    notification_helper: TuyaNotificationHelper,
    entity_registry: er.EntityRegistry,
) -> None:
    """The category mapping respects each product's scale and bitmap labels."""
    other = await create_device(hass, "qccdz_tpxwc9j5cmqnv5cm")
    other.id = "other_charger"
    other.product_id = mock_device.product_id
    power_spec = json.loads(other.status_range["charge_power"].values)
    power_spec["scale"] = 1
    other.status_range["charge_power"].values = json.dumps(power_spec)
    other.status["charge_power"] = 20
    fault_spec = json.loads(other.status_range["fault"].values)
    fault_spec["label"] = list(reversed(fault_spec["label"]))
    other.status_range["fault"].values = json.dumps(fault_spec)
    other.status["fault"] = 1
    await initialize_entry(hass, mock_manager, mock_config_entry, [mock_device, other])
    power = lookup(entity_registry, other, Platform.SENSOR, "charge_power")
    fault = lookup(entity_registry, other, Platform.BINARY_SENSOR, "charger_fault")
    assert float(hass.states.get(power).state) == 2
    assert hass.states.get(fault).attributes["active_flags"] == ["high_temp"]
    await notification_helper.async_send_device_update(
        mock_device, {"charge_power": 3, "fault": 1}
    )
    first_fault = lookup(
        entity_registry, mock_device, Platform.BINARY_SENSOR, "charger_fault"
    )
    assert hass.states.get(first_fault).attributes["active_flags"] == ["ov_cr"]
    assert float(hass.states.get(power).state) == 2
    assert hass.states.get(fault).attributes["active_flags"] == ["high_temp"]


@pytest.mark.parametrize(
    ("enum_range", "reported", "expected"),
    [
        pytest.param(
            ["connected", "disconnected"],
            "connected",
            STATE_UNKNOWN,
            id="different-enum-semantics",
        ),
        pytest.param(
            ["controlpi_9v", "ventilation_required"],
            "ventilation_required",
            STATE_UNKNOWN,
            id="unclassified-valid-state",
        ),
        pytest.param(
            ["controlpi_12v"],
            "controlpi_9v",
            STATE_UNKNOWN,
            id="value-outside-declared-range",
        ),
        pytest.param(
            ["controlpi_12v", "controlpi_9v"],
            "controlpi_12v",
            "off",
            id="explicit-disconnected",
        ),
        pytest.param(
            ["controlpi_12v", "controlpi_9v"],
            "controlpi_9v",
            "on",
            id="explicit-connected",
        ),
    ],
)
async def test_connection_enum_semantics(
    hass: HomeAssistant,
    mock_manager: Manager,
    mock_config_entry: MockConfigEntry,
    mock_device: CustomerDevice,
    entity_registry: er.EntityRegistry,
    enum_range: list[str],
    reported: str,
    expected: str,
) -> None:
    """Only explicitly mapped values imply a connected or disconnected vehicle."""
    mock_device.status_range["connection_state"].values = json.dumps(
        {"range": enum_range}
    )
    mock_device.status["connection_state"] = reported
    await initialize_entry(hass, mock_manager, mock_config_entry, mock_device)
    connected = lookup(
        entity_registry, mock_device, Platform.BINARY_SENSOR, "charger_connected"
    )
    assert hass.states.get(connected).state == expected


@pytest.mark.parametrize(
    ("request_type", "request_spec", "reported"),
    [
        ("Enum", '{"range":["charge","disabled","discharge"]}', "disabled"),
        ("Boolean", "{}", False),
    ],
)
async def test_other_pid_does_not_gain_product_entities(
    hass: HomeAssistant,
    mock_manager: Manager,
    mock_config_entry: MockConfigEntry,
    mock_device: CustomerDevice,
    entity_registry: er.EntityRegistry,
    request_type: str,
    request_spec: str,
    reported: str | bool,
) -> None:
    """Same category and DP names do not select another product's definitions."""
    other = await create_device(hass, "qccdz_tpxwc9j5cmqnv5cm")
    other.id = "other_product_device"
    other.product_id = "another_product"
    other.function["charge_discharge"].type = request_type
    other.function["charge_discharge"].values = request_spec
    other.status_range["charge_discharge"].type = request_type
    other.status_range["charge_discharge"].values = request_spec
    other.status["charge_discharge"] = reported
    await initialize_entry(hass, mock_manager, mock_config_entry, [mock_device, other])
    for key in ("cur_current", "cur_voltage"):
        assert (
            entity_registry.async_get_entity_id(
                Platform.SENSOR, DOMAIN, f"tuya.{other.id}{key}"
            )
            is None
        )
    assert lookup(entity_registry, other, Platform.SENSOR, "charge_power")
    assert lookup(entity_registry, mock_device, Platform.SWITCH, "charge_discharge")
    assert (
        entity_registry.async_get_entity_id(
            Platform.SWITCH, DOMAIN, f"tuya.{other.id}charge_discharge"
        )
        is None
    )
    assert (
        entity_registry.async_get_entity_id(
            Platform.BINARY_SENSOR, DOMAIN, f"tuya.{other.id}charger_connected"
        )
        is None
    )
    assert (
        entity_registry.async_get_entity_id(
            Platform.BINARY_SENSOR, DOMAIN, f"tuya.{other.id}charger_fault"
        )
        is None
    )


@pytest.mark.parametrize(
    ("code", "key"),
    [("connection_state", "charger_connected"), ("fault", "charger_fault")],
)
async def test_unsupported_product_definition_does_not_create_fallback(
    hass: HomeAssistant,
    mock_manager: Manager,
    mock_config_entry: MockConfigEntry,
    mock_device: CustomerDevice,
    entity_registry: er.EntityRegistry,
    code: str,
    key: str,
) -> None:
    """A wrong DP type cannot create a misleading default Boolean sensor."""
    mock_device.status_range[code].type = "Boolean"
    mock_device.function.pop(code, None)
    mock_device.status[code] = True
    await initialize_entry(hass, mock_manager, mock_config_entry, mock_device)
    assert (
        entity_registry.async_get_entity_id(
            Platform.BINARY_SENSOR, DOMAIN, f"tuya.{mock_device.id}{key}"
        )
        is None
    )
