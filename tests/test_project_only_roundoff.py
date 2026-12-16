import torch
from mvpg_run.claim_feedback.optimization import response_step

def test_project_only_roundoff():
    rng = torch.Generator().manual_seed(42)
    repairs = 0
    for _ in range(128):
        p = torch.nn.Parameter(torch.zeros(256))
        a, b = torch.randn(2, 256, generator=rng)
        b = b + a
        opt = torch.optim.AdamW([p], lr=.002, weight_decay=0.)
        r = response_step([p], p @ a, p @ b, mode="project_only",
                          optimizer=opt, lr=.002, max_update_norm=.01)
        assert not r["skipped"], r["reason"]
        assert r["positive_dot"] <= 0 and r["actual_positive_dot"] <= 0
        assert r["actual_correction_dot"] > 0 and r["beta_used"] == 0
        repairs += int(r.get("projection_roundoff_repaired", False))
    assert repairs > 0
    print("repaired", repairs, "of 128")
    opt = torch.optim.AdamW([p], lr=.002)
    r = response_step([p], p[0], p[0], mode="project_only", optimizer=opt,
                      lr=.002, max_update_norm=.01)
    assert r["skipped"] and not opt.state

if __name__ == "__main__":
    test_project_only_roundoff()
