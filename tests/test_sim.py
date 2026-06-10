"""End-to-end claims of the demo: the monitor separates a stable loop from an
unstable one and beats the naive eval-loss alarm on lead time."""

from lyapmon.sim import SimConfig, run_simulation


def test_stable_loop_never_alarms():
    # g * amplification = 0.3 * 1.6 = 0.48 < 1: contractive loop
    result = run_simulation(SimConfig(feedback_gain=0.3, cycles=80, seed=11))
    assert result.lyapmon_detect is None


def test_unstable_loop_is_detected():
    # g * amplification = 0.65 * 1.6 = 1.04 > 1: slow divergence
    result = run_simulation(SimConfig(feedback_gain=0.65, cycles=80, seed=11))
    assert result.lyapmon_detect is not None


def test_lead_time_over_naive_eval_alarm():
    leads = []
    for seed in range(10):
        result = run_simulation(SimConfig(feedback_gain=0.65, cycles=120, seed=seed))
        assert result.lyapmon_detect is not None, f"missed unstable loop (seed {seed})"
        naive = result.naive_detect if result.naive_detect is not None else 120
        leads.append(naive - result.lyapmon_detect)
    assert sum(leads) / len(leads) >= 2, f"mean lead too small: {leads}"
    assert min(leads) >= -2, f"monitor badly behind the naive alarm: {leads}"


def test_label_delay_widens_the_lead():
    prompt = run_simulation(SimConfig(feedback_gain=0.65, cycles=120, seed=7))
    delayed = run_simulation(SimConfig(feedback_gain=0.65, cycles=120, seed=7, label_delay=5))
    assert delayed.lyapmon_detect == prompt.lyapmon_detect  # label-free observables
    assert delayed.lead_time > prompt.lead_time


def test_detection_after_warmup_not_during():
    result = run_simulation(SimConfig(feedback_gain=0.65, cycles=80, seed=3))
    assert result.lyapmon_detect is None or result.lyapmon_detect >= result.config.warmup
