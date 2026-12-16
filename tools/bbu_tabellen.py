"""Rechnet bbu_tabelle.json: alle Instanzen, Verfahren und Breiten mit 300 gekoppelten Läufen, dazu das Kappungs-Experiment (S1, B bis 100 000, Breiten 1 und 0,5).

Aufruf (im Demo-Ordner): python tools/bbu_tabellen.py [Zahl der Prozesse]
Jeder Prozess rechnet mit einem Thread; die Reihenfolge der Aufträge hat keinen Einfluss auf die Werte."""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bbu_constants as C  # noqa: E402
import bbu_tables as T  # noqa: E402


def jobs():
    out = [("cap", "S1", label, cap, width) for width in C.CAP_WIDTHS for label, cap in zip(T.CAP_METHODS, (True, False))]
    for name in C.INSTANCES:
        for method in C.METHODS:
            widths = C.WIDTHS if method in C.WIDTH_METHODS else (C.DEFAULT_WIDTH,)
            out += [("cell", name, method, w) for w in widths]
    return out


def run_job(job):
    t0 = time.perf_counter()
    if job[0] == "cap":
        result = T.cap_cell(job[1], job[3], C.TABLE_LONG_BUDGETS, job[4])
    else:
        result = T.cell(job[1], job[2], job[3])
    return job, result, time.perf_counter() - t0


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, (os.cpu_count() or 2) // 2)
    table = {"meta": {"runs": C.TABLE_RUNS, "seed": C.TABLE_SEED, "budgets": list(C.TABLE_BUDGETS), "long_budgets": list(C.TABLE_LONG_BUDGETS)}, "cells": {}, "cap": {}}
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for job, result, seconds in pool.map(run_job, jobs()):
            if job[0] == "cap":
                table["cap"].setdefault(job[1], {}).setdefault(f"{job[4]:g}", {})[job[2]] = result
            else:
                _, name, method, width = job
                table["cells"].setdefault(name, {}).setdefault(method, {})[T.width_key(method, width)] = result
            print(f"fertig {job}: {seconds:.0f} s (gesamt {time.perf_counter() - start:.0f} s)", flush=True)
    T.PATH.write_text(json.dumps(table, indent=1, sort_keys=True), encoding="utf-8")
    print(f"geschrieben: {T.PATH} ({time.perf_counter() - start:.0f} s)")


if __name__ == "__main__":
    main()
