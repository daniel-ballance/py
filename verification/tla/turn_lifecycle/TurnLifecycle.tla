---------------------------- MODULE TurnLifecycle ----------------------------
EXTENDS Integers, FiniteSets

CONSTANTS MaxTurns, MaxTokens

VARIABLES
    session_id,
    phase,
    active_runs,
    completed_turns,
    input_tokens,
    output_tokens,
    pending_steers

vars == <<session_id, phase, active_runs, completed_turns, input_tokens, output_tokens, pending_steers>>

Sessions == {1, 2}
Phases == {"idle", "running", "cancelling"}
TokenDeltas == {0, 10}

Init ==
    /\ session_id = 1
    /\ phase = "idle"
    /\ active_runs = 0
    /\ completed_turns = 0
    /\ input_tokens = 0
    /\ output_tokens = 0
    /\ pending_steers = 0

StartTurn ==
    /\ phase = "idle"
    /\ completed_turns < MaxTurns
    /\ phase' = "running"
    /\ active_runs' = active_runs + 1
    /\ UNCHANGED <<session_id, completed_turns, input_tokens, output_tokens, pending_steers>>

RequestSteer ==
    /\ phase = "running"
    /\ pending_steers < 3
    /\ pending_steers' = pending_steers + 1
    /\ UNCHANGED <<session_id, phase, active_runs, completed_turns, input_tokens, output_tokens>>

ReleaseSteer ==
    /\ phase = "running"
    /\ pending_steers > 0
    /\ pending_steers' = pending_steers - 1
    /\ UNCHANGED <<session_id, phase, active_runs, completed_turns, input_tokens, output_tokens>>

ReleaseAll ==
    /\ phase = "running"
    /\ pending_steers > 0
    /\ pending_steers' = 0
    /\ UNCHANGED <<session_id, phase, active_runs, completed_turns, input_tokens, output_tokens>>

RequestCancel ==
    /\ phase = "running"
    /\ phase' = "cancelling"
    /\ pending_steers' = 0
    /\ UNCHANGED <<session_id, active_runs, completed_turns, input_tokens, output_tokens>>

FinishTurn(in_d, out_d) ==
    /\ phase \in {"running", "cancelling"}
    /\ in_d \in TokenDeltas
    /\ out_d \in TokenDeltas
    /\ input_tokens + in_d <= MaxTokens
    /\ output_tokens + out_d <= MaxTokens
    /\ phase' = "idle"
    /\ pending_steers' = 0
    /\ active_runs' = active_runs - 1
    /\ completed_turns' = completed_turns + 1
    /\ input_tokens' = input_tokens + in_d
    /\ output_tokens' = output_tokens + out_d
    /\ UNCHANGED <<session_id>>

SwitchSession(target) ==
    /\ phase = "idle"
    /\ target \in Sessions
    /\ target # session_id
    /\ session_id' = target
    /\ completed_turns' = 0
    /\ input_tokens' = 0
    /\ output_tokens' = 0
    /\ UNCHANGED <<phase, active_runs, pending_steers>>

ResumeCurrent ==
    /\ phase = "idle"
    /\ UNCHANGED vars

RejectInvalidWhileActive ==
    /\ phase # "idle"
    /\ UNCHANGED vars

Next ==
    \/ StartTurn
    \/ RequestSteer
    \/ ReleaseSteer
    \/ ReleaseAll
    \/ RequestCancel
    \/ \E in_d \in TokenDeltas, out_d \in TokenDeltas : FinishTurn(in_d, out_d)
    \/ \E s \in Sessions : SwitchSession(s)
    \/ ResumeCurrent
    \/ RejectInvalidWhileActive

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ session_id \in Sessions
    /\ phase \in Phases
    /\ active_runs \in 0..1
    /\ completed_turns \in 0..MaxTurns
    /\ input_tokens \in 0..MaxTokens
    /\ output_tokens \in 0..MaxTokens
    /\ pending_steers \in 0..3

OnlyRunningCanSteer ==
    pending_steers > 0 => phase = "running"

SteeringPreservesRun ==
    [][(pending_steers' # pending_steers /\ phase' = "running") =>
        (phase = "running" /\ active_runs' = active_runs /\ session_id' = session_id
        /\ completed_turns' = completed_turns /\ input_tokens' = input_tokens
        /\ output_tokens' = output_tokens)]_vars

DeliverySize ==
    [][(phase = "running" /\ phase' = "running" /\ pending_steers' < pending_steers) =>
        (pending_steers' = pending_steers - 1 \/ pending_steers' = 0)]_vars

SingleActiveRun ==
    (phase = "idle") <=> (active_runs = 0)

CancellingHasActiveRun ==
    (phase = "cancelling") => (active_runs = 1)

SessionSwitchOnlyWhenIdle ==
    [][(session_id' # session_id) => (phase = "idle" /\ phase' = "idle" /\ active_runs = 0)]_vars

TokensMonotonicWithinSession ==
    [][(session_id' = session_id) => (
        input_tokens' >= input_tokens
        /\ output_tokens' >= output_tokens
        /\ completed_turns' >= completed_turns
    )]_vars

=============================================================================
