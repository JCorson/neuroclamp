# Protocols

Stimuli for current- and voltage-clamp simulations. Each protocol type has a
record class that checks its parameters when it is created and builds its
stimulus from them. The dispatchers (`build_current_protocol`,
`build_voltage_protocol`) select the record by protocol type name.

## Dispatchers

::: neuroclamp.build_current_protocol

::: neuroclamp.build_voltage_protocol

## Protocol records

::: neuroclamp.ClampProtocol

### Current clamp

::: neuroclamp.CurrentStepProtocol

::: neuroclamp.CurrentRampProtocol

::: neuroclamp.CurrentPulseTrainProtocol

::: neuroclamp.SinusoidalProtocol

::: neuroclamp.ChirpProtocol

::: neuroclamp.NoiseProtocol

### Voltage clamp

::: neuroclamp.VoltageStepProtocol

::: neuroclamp.VoltageRampProtocol

::: neuroclamp.VoltagePulseTrainProtocol

::: neuroclamp.InactivationProtocol
