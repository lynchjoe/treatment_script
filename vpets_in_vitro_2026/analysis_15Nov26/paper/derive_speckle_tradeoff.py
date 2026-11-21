"""Derived table for the speckle-tracking latency / noise trade-off figure (25 sub-aperture layouts).

Reads `speckle_compare.csv` of the analysis folder (one row per layout n_sub x n_el) and the two
bulk-readout checkout records of 14 Nov 2026, and writes `derived/speckle_tradeoff.csv`.

Latency per estimate = acquisition + transfer + computation:

  * acquisition_ms: one transmit per sub-aperture, sequential, 200 us each (modelled; taken from
    `speckle_compare.csv`).
  * transfer_ms: RF bytes of one estimate divided by the MEASURED bulk readout rate, the mean of
    `result.MB_per_s` over `TRANSFER_JSON` (whole array, read out after a loop of 1000 iterations;
    1 MB = 1e6 bytes). This leaves out any per-request overhead of reading one pulse as it is taken
    and assumes a sub-aperture's channels read out at the aggregate rate of the full array.
  * compute_ms: measured, single-threaded numpy on the analysis computer (from the table).

The `transfer_ms` / `total_ms` columns of `speckle_compare.csv` use a planning rate of
`PLANNING_MB_S` instead; they are recomputed here from the byte count and kept as
`transfer_planning_ms` / `total_planning_ms` for reference.

    ~/.venvs/vpets_in_vitro/bin/python derive_speckle_tradeoff.py
"""
import csv
import json
import os

import numpy as np

import paper_style as ps

TRANSFER_JSON = ("checkout/14Nov26/transfer_140722.json",
                 "checkout/14Nov26/transfer_144627.json")   # bulk-readout records, relative to the raw root
PLANNING_MB_S = 37.0                    # MB/s, planning rate behind transfer_ms of speckle_compare.csv
BYTES_PER_MB  = 1e6                     # bytes, as in the checkout records (wire_bytes / transfer_s)


def measured_rate_mb_s() -> tuple:
    """Bulk readout rate of each checkout record.

    :returns: tuple of MB/s, one per file of `TRANSFER_JSON`.
    """
    out = []
    for rel in TRANSFER_JSON:
        with open(os.path.join(ps.RAW_DIR, rel)) as fh:
            res = json.load(fh)["result"]
        assert res["complete"] and abs(res["wire_bytes"] / res["transfer_s"] / BYTES_PER_MB - res["MB_per_s"]) < 1e-6
        out.append(float(res["MB_per_s"]))
    return tuple(out)


def main() -> None:
    rates = measured_rate_mb_s()
    rate = float(np.mean(rates))
    src = list(csv.DictReader(open(os.path.join(ps.ANALYSIS_DIR, "speckle_compare.csv"))))
    rows = []
    for x in src:
        acq, comp, nbytes = float(x["acquisition_ms"]), float(x["compute_ms"]), int(x["rf_bytes"])
        tr = 1e3 * nbytes / (rate * BYTES_PER_MB)                 # ms at the measured rate
        tr_plan = 1e3 * nbytes / (PLANNING_MB_S * BYTES_PER_MB)   # ms at the planning rate
        assert abs(tr_plan - float(x["transfer_ms"])) < 1e-3
        rows.append(dict(n_sub=int(x["n_sub"]), n_el=int(x["n_el"]), acquisition_ms=acq, transfer_ms=tr, compute_ms=comp,
                         total_ms=acq + tr + comp, noise_mm=float(x["noise_mm"]), rf_bytes=nbytes, rate_MB_s=rate,
                         transfer_planning_ms=tr_plan, total_planning_ms=acq + tr_plan + comp))
    with open(ps.derived("speckle_tradeoff.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows([{k: ("%.5g" % v if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    print("measured bulk rate: %s MB/s, mean %.2f MB/s" % (", ".join("%.2f" % r for r in rates), rate))
    print("n_sub n_el | acq + transfer + compute = total ms (at %.0f MB/s: transfer, total) | noise mm" % PLANNING_MB_S)
    for r in rows:
        print("  %2d  %2d  | %.2f + %.3f + %.3f = %.3f (%.3f, %.3f) | %.4f" % (
            r["n_sub"], r["n_el"], r["acquisition_ms"], r["transfer_ms"], r["compute_ms"], r["total_ms"],
            r["transfer_planning_ms"], r["total_planning_ms"], r["noise_mm"]))


if __name__ == "__main__":
    main()
