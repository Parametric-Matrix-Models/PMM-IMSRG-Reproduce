import numpy as np
import os
import warnings
import datetime

r"""

Near the bottom of each result file will be a block like:

===================================================================================
          JobID |            64123095 |      64123095.batch |     64123095.extern |
        JobName |         Name_of_Job |               batch |              extern |
           User |              yukang |                     |                     |
       NodeList |             acm-028 |             acm-028 |             acm-028 |
         NNodes |                   1 |                   1 |                   1 |
         NTasks |                     |                   1 |                   1 |
          NCPUS |                  16 |                  16 |                  16 |
      AllocGRES |                     |                     |                     |
         ReqMem |                 32G |                     |                     |
      Timelimit |            04:00:00 |                     |                     |
        Elapsed |            00:11:13 |            00:11:13 |            00:11:13 |
       TotalCPU |            00:00:00 |            02:52:03 |            00:00:00 |
     AveCPULoad |                     |             15.3388 |                     |
         MaxRSS |                     |            3560444K |                     |
      MaxVMSize |                     |                     |                     |
          Start | 2025-11-15T11:40:09 | 2025-11-15T11:40:09 | 2025-11-15T11:40:09 |
            End |             Unknown |             Unknown |             Unknown |
       ExitCode |                 0:0 |                 0:0 |                 0:0 |
          State |             RUNNING |             RUNNING |             RUNNING |
===================================================================================

From this we extract the NodeList (which will be a single node), TotalCPU, and
MaxRSS.

From a dictionary of Nodes to their estimated single-core FLOPS, we can then
estimate the total FLOPS used. We convert the MaxRSS to GB and then find the
peak memory used.

"""


def read_result_file(filepath):

    # find the line starting with "\s*NodeList\s*\|"
    with open(filepath, "r") as f:
        lines = f.readlines()
    nodelist = None
    totaltime = None
    totalcpu = None
    maxrss = None
    for line in lines:
        sline = line.strip()
        if sline.startswith("NodeList |"):
            # split the sline by '|' and strip whitespace
            parts = [part.strip() for part in sline.split("|")]
            nodelist = parts[1]
        elif sline.startswith("TotalCPU |"):
            parts = [part.strip() for part in sline.split("|")]
            totalcpu = parts[2]
        elif sline.startswith("MaxRSS |"):
            parts = [part.strip() for part in sline.split("|")]
            maxrss = parts[2]
        elif sline.startswith("Elapsed |"):
            parts = [part.strip() for part in sline.split("|")]
            totaltime = parts[2]

    if nodelist is None or totalcpu is None or maxrss is None:
        warnings.warn(f"Could not find data in {filepath}")

    return nodelist, totalcpu, maxrss, totaltime


def parse_all(path):
    node = {}
    total_cpu = {}
    total_time = {}
    max_rss = {}
    for filename in os.listdir(path):
        if not filename.startswith("ImsrgOutput_"):
            print(f"Skipping non-result file {filename}")
            continue
        filepath = os.path.join(path, filename)
        node_, total_cpu_, max_rss_, total_time_ = read_result_file(filepath)
        if (
            node_ is None
            or total_cpu_ is None
            or max_rss_ is None
            or total_time_ is None
        ):
            continue
        node[filename] = node_
        total_cpu[filename] = total_cpu_
        max_rss[filename] = max_rss_
        total_time[filename] = total_time_

    # convert total_cpu_list from "DD-HH:MM:SS" to total seconds
    total_cpu_seconds = {}
    for filename, total_cpu_ in total_cpu.items():
        if total_cpu_ == "Unknown":
            total_cpu_seconds[filename] = None
            continue
        try:
            if "-" in total_cpu_:
                days, time_str = total_cpu_.split("-")
                days = int(days)
            else:
                days = 0
                time_str = total_cpu_
            hours, minutes, seconds = map(int, time_str.split(":"))
            total_seconds = (
                days * 24 * 3600 + hours * 3600 + minutes * 60 + seconds
            )
            total_cpu_seconds[filename] = total_seconds
        except Exception as e:
            warnings.warn(f"Could not parse TotalCPU '{total_cpu_}': {e}")
            total_cpu_seconds[filename] = None

    total_time_seconds = {}
    for filename, total_time_ in total_time.items():
        if total_time_ == "Unknown":
            total_time_seconds[filename] = None
            continue
        try:
            if "-" in total_time_:
                days, time_str = total_time_.split("-")
                days = int(days)
            else:
                days = 0
                time_str = total_time_
            hours, minutes, seconds = map(int, time_str.split(":"))
            total_seconds = (
                days * 24 * 3600 + hours * 3600 + minutes * 60 + seconds
            )
            total_time_seconds[filename] = total_seconds
        except Exception as e:
            warnings.warn(f"Could not parse Elapsed '{total_time_}': {e}")
            total_time_seconds[filename] = None

    # convert max_rss_list from "<number>K|M|G|T" to GB
    # there are 1024K in a MB, 1024M in a GB, 1024G in a TB
    # not using 1000-based units, since this is RAM not disk space
    max_rss_gb = {}
    for filename, max_rss_ in max_rss.items():
        try:
            if max_rss_.endswith("K"):
                max_rss_gb[filename] = float(max_rss_[:-1]) / (1024 * 1024)
            elif max_rss_.endswith("M"):
                max_rss_gb[filename] = float(max_rss_[:-1]) / 1024
            elif max_rss_.endswith("G"):
                max_rss_gb[filename] = float(max_rss_[:-1])
            elif max_rss_.endswith("T"):
                max_rss_gb[filename] = float(max_rss_[:-1]) * 1024
            else:
                raise ValueError(f"Unknown unit in MaxRSS '{max_rss_}'")
        except Exception as e:
            raise ValueError(f"Could not parse MaxRSS '{max_rss_}': {e}")

    return node, total_cpu_seconds, max_rss_gb, total_time_seconds


if __name__ == "__main__":
    path = "RawData/WithChiral/ProductionRun_EMN450/"

    node, total_cpu, max_rss, total_time = parse_all(path)

    print("\n" * 5)

    max_cpu_job = max(total_cpu, key=total_cpu.get)
    min_cpu_job = min(total_cpu, key=total_cpu.get)

    max_rss_job = max(max_rss, key=max_rss.get)
    min_rss_job = min(max_rss, key=max_rss.get)

    # total CPU time across all jobs
    total_cpu_time = sum(
        cpu_time for cpu_time in total_cpu.values() if cpu_time is not None
    )
    print(
        f"Total CPU time across all jobs: {total_cpu_time:.2E} seconds"
        f" ({total_cpu_time / 3600:.2E} hours)"
        f" ({total_cpu_time / (3600 * 24):.2E} days)"
        f" ({total_cpu_time / (3600 * 24 * 365):.2E} years)"
    )

    # all acm nodes are AMD EPYC 7763, which is 128 logical cores, with a peak
    # theoretical FLOPS of 5.02 TFLOPS (double precision, if all cores boosted)
    # source: NASA
    # (https://www.nas.nasa.gov/hecc/support/kb/amd-milan-processors_688.html)
    # the per-cycle 64-bit FLOPS per logical core is 16, so at 2.445 GHz we
    # have
    acm_flops_per_core = 16 * 2.445e9

    acm_kw_per_core = (
        1.6 / 2 / 128
    )  # estimate 1.6 kW per node, two sockets per node, and 128 logical cores per node

    flop_dict = {f"acm-{i:03d}": acm_flops_per_core for i in range(99)}
    kw_dict = {f"acm-{i:03d}": acm_kw_per_core for i in range(99)}

    # estimate the total FLOPS used for each job
    estimated_flops = {
        filename: flop_dict[node[filename]] * total_cpu[filename]
        for filename in node
    }
    estimated_kw_hours = {
        filename: kw_dict[node[filename]] * total_cpu[filename] / 60 / 60
        for filename in node
    }

    electricity_cost_per_kwh = 0.18  # USD per kWh, this is a rough estimate

    total_estimated_flops = sum(
        flops for flops in estimated_flops.values() if flops is not None
    )
    total_estimated_kw_hours = sum(
        kw_hours
        for kw_hours in estimated_kw_hours.values()
        if kw_hours is not None
    )
    total_electricity_cost = (
        total_estimated_kw_hours * electricity_cost_per_kwh
    )
    print(
        "Total estimated FLOPS across all jobs:"
        f" {total_estimated_flops:.2E} FLOPS"
    )
    print(
        "Total estimated energy consumption across all jobs:"
        f" {total_estimated_kw_hours:.2E} kWh"
    )
    print(
        "Total estimated electricity cost across all jobs:"
        f" ${total_electricity_cost:.2E}"
    )

    min_cpu_time = total_cpu[min_cpu_job]
    max_cpu_time = total_cpu[max_cpu_job]
    min_max_rss = max_rss[min_rss_job]
    max_max_rss = max_rss[max_rss_job]

    print("CPU time range across all jobs:")
    print(
        f"Min CPU time: {min_cpu_time:.2E} seconds"
        f" ({min_cpu_time / 3600:.2E} hours)"
        f" ({min_cpu_time / (3600 * 24):.2E} days)"
        f" ({min_cpu_time / (3600 * 24 * 365):.2E} years)"
    )
    print(
        f"Max CPU time: {max_cpu_time:.2E} seconds"
        f" ({max_cpu_time / 3600:.2E} hours)"
        f" ({max_cpu_time / (3600 * 24):.2E} days)"
        f" ({max_cpu_time / (3600 * 24 * 365):.2E} years)"
    )
    print("Memory usage range across all jobs:")
    print(f"Min MaxRSS: {min_max_rss:.2f} GB")
    print(f"Max MaxRSS: {max_max_rss:.2f} GB")

    # range of wall-clock time across all jobs
    min_wall_time = min(
        wall_time for wall_time in total_time.values() if wall_time is not None
    )
    max_wall_time = max(
        wall_time for wall_time in total_time.values() if wall_time is not None
    )
    print("Wall-clock time range across all jobs:")
    print(
        f"Min wall-clock time: {min_wall_time:.2E} seconds"
        f" ({min_wall_time / 3600:.2E} hours)"
        f" ({min_wall_time / (3600 * 24):.2E} days)"
        f" ({min_wall_time / (3600 * 24 * 365):.2E} years)"
    )
    print(
        f"Max wall-clock time: {max_wall_time:.2E} seconds"
        f" ({max_wall_time / 3600:.2E} hours)"
        f" ({max_wall_time / (3600 * 24):.2E} days)"
        f" ({max_wall_time / (3600 * 24 * 365):.2E} years)"
    )

    # range for a single run
    min_kw_hours = min(
        kw_hours
        for kw_hours in estimated_kw_hours.values()
        if kw_hours is not None
    )
    max_kw_hours = max(
        kw_hours
        for kw_hours in estimated_kw_hours.values()
        if kw_hours is not None
    )
    min_electricity_cost = min_kw_hours * electricity_cost_per_kwh
    max_electricity_cost = max_kw_hours * electricity_cost_per_kwh

    print(
        "Estimated energy consumption range for a single run:"
        f" {min_kw_hours:.2E} kWh - {max_kw_hours:.2E} kWh"
    )
    print(
        "Estimated electricity cost range for a single run:"
        f" ${min_electricity_cost:.2E} - ${max_electricity_cost:.2E}"
    )

    # print peak memory used across all jobs
    peak_memory_gb = max(max_rss.values())
    print(f"Peak memory used across all jobs: {peak_memory_gb:.2f} GB")
