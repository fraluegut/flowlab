"""Roof rainwater harvesting model."""
from flowlab.core.rainwater import Cistern, Gutter, RoofPlane, hyetograph, simulate


def test_rainwater_mass_balance():
    rain = hyetograph([(0, 0), (10, 200), (20, 0)])
    roof, gut, cis = RoofPlane(6, 10, 25), Gutter(10), Cistern(4.0, 2.0, 0.0)
    recs = simulate(rain, roof, gut, cis, t_end=3600, every=60)
    assert abs(recs[-1]["balance_error"]) < 1e-9
    assert recs[-1]["overflow_gutter"] > 0  # 200 mm/h exceeds the outlet
    # steady state: constant rain -> roof outflow equals rain on the plan area
    rain2 = hyetograph([(0, 60), (60, 60)])
    roof2 = RoofPlane(6, 10, 25, loss_mm=0.0)
    for _ in range(1800):
        q = roof2.step(2.0, rain2(0))
    assert abs(q / (rain2(0) * roof2.plan_area) - 1) < 1e-3


def test_callback_receives_every_record():
    seen = []
    recs = simulate(hyetograph([(0, 30), (5, 0)]), RoofPlane(4, 5, 30), Gutter(5), Cistern(1.0, 1.0, 0.0),
                    t_end=600, every=120, callback=seen.append)
    assert seen == recs and len(recs) >= 5
