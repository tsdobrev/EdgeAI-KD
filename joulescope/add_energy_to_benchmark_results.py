import pandas as pd
import os

def add_power_consumption_to_benchmark_results(power_file, benchmark_file):
    """Adds energy consumption to the benchmark results by matching timestamps from the power file with the evaluation start and end times in the benchmark file."""
    # load data
    df_power = pd.read_csv(power_file)
    df_bench = pd.read_csv(benchmark_file)

    time_col = df_power.columns[0]
    
    # create a lookup mapping: timestamp -> energy
    # Parse power times, add 2 hours, and convert back to the exact string format for matching
    adjusted_times = (
        pd.to_datetime(df_power[time_col], format="%Y%m%dT%H%M%SZ") 
        + pd.Timedelta(hours=2)
    ).dt.strftime("%Y%m%dT%H%M%SZ")
    
    energy_lookup = dict(zip(adjusted_times, df_power['energy']))

    # calculate energy consumed for each repetition
    # Using .map() to look up the exact string match for start and end times
    def calculate_diff(row):
        start_time = row['eval_start'].strip()
        end_time = row['eval_end'].strip()
        # energy_at(eval_end) - energy_at(eval_start)
        return energy_lookup[end_time] - energy_lookup[start_time]

    df_bench['energy_consumed'] = df_bench.apply(calculate_diff, axis=1)

    # overwrite the original benchmark file with the new column
    df_bench.to_csv(benchmark_file, index=False)

    print(f"Updated benchmark file (with energy_consumed) saved to {benchmark_file}")
    return df_bench


if __name__ == "__main__":
    add_power_consumption_to_benchmark_results(
        power_file='./data/paper-clip-both-ds-20260521_143650-JS110-000436.csv',
        benchmark_file='../experiments/cifar10/results/benchmark_cifar10_20260521-T163613_clip.csv',
    )