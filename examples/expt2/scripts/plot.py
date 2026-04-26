import os
import subprocess
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import pandas as pd

EXPT_NAME = "expt2"
SOLVER_PATH = f"./bin/debug/{EXPT_NAME}"

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "cm",
})

def get_test_data(z_init: np.ndarray):
    EPS = 1e-6
    DENSE = 20

    z_test = np.concatenate([z_init[1:] - EPS, z_init[:-1] + EPS, np.linspace(z_init[0], z_init[-1], DENSE)])
    z_test = z_test[~np.isin(z_test, z_init, assume_unique=True)]
    z_test = np.unique(np.round(z_test, 10, out=z_test))

    nu_test = np.concatenate([np.linspace(-1, -EPS, z_test.size//2), np.linspace(EPS, 1, z_test.size//2)])

    return z_test, nu_test

def write_test_data(z_test: np.ndarray, nu_test: np.ndarray):
    M = 100000
    N = 50
    T = z_test.size * nu_test.size

    print(f"{M} {N} {T}")

    input_data = f"{M} {N} {T}\n{"\n".join(f"{z:.12f} {nu:.12f}" for z in z_test for nu in nu_test)}"

    os.makedirs(f"./examples/{EXPT_NAME}/data", exist_ok=True)
    with open(f"./examples/{EXPT_NAME}/data/test.in", 'w') as f:
        print(input_data, file=f)

def write_bench_data(z_test: np.ndarray, nu_test: np.ndarray):
    M = 1000000
    N = 50
    T = 4

    print(f"{M} {N} {T}")
    zz = [z_test[z_test.size // 4 - 1], z_test[z_test.size // 4 * 3 - 1]]
    nn = [-0.5, 0.5]

    input_data = f"{M} {N} {T}\n{"\n".join(f"{z:.12f} {nu:.12f}" for z in zz for nu in nn)}"

    os.makedirs(f"./examples/{EXPT_NAME}/data", exist_ok=True)
    with open(f"./examples/{EXPT_NAME}/data/bench.in", 'w') as f:
        print(input_data, file=f)

def run_method(name: str):
    subprocess.run([SOLVER_PATH, name])

def get_bounded_edges(centers, abs_min, abs_max):
    return np.concatenate([[abs_min], (centers[1:] + centers[:-1]) / 2, [abs_max]])

def plot_heatmaps(df: pd.DataFrame, z_init: np.ndarray, name: str):
    os.makedirs(f"./examples/{EXPT_NAME}/plots", exist_ok=True)

    pv1 = df.pivot(index='z', columns='nu', values=f'{name}1')
    pv2 = df.pivot(index='z', columns='nu', values=f'{name}2')

    i_max = max(max(df[f'{name}1']),max(df[f'{name}2']))
    if name == "rel":
        i_max = min(i_max, 1)

    z_edges = get_bounded_edges(np.unique(df['z']), z_init[0], z_init[-1])
    nu_edges = get_bounded_edges(np.unique(df['nu']), -1.0, 1.0)

    fig = plt.figure("floating", figsize=(48/4, 20/4))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.0, 0.2, 1.0, 0.15, 0.05], wspace=0)

    ax1 = fig.add_subplot(gs[0, 0])
    im1 = ax1.pcolormesh(nu_edges, z_edges, pv1.values, norm=colors.PowerNorm(gamma=0.2, vmin=0, vmax=i_max), cmap='magma')
    ax1.set_xlabel("Cosine, $\\nu$", fontsize=12)
    ax1.set_ylabel("Depth, $z$", fontsize=12)
    ax1.set_xlim(-1.0, 1.0)
    ax1.set_ylim(z_init[0], z_init[-1])
    ax1.set_xticks(np.arange(-1.0, 1.1, 0.2))
    ax1.set_yticks(np.arange(z_init[0], z_init[-1] + 0.1, 0.5))
    ax1.invert_yaxis()
    ax1.set_box_aspect(1)
    ax1.set_title("(a)", y=-0.2)

    ax2 = fig.add_subplot(gs[0, 2])
    im2 = ax2.pcolormesh(nu_edges, z_edges, pv2.values, norm=colors.PowerNorm(gamma=0.2, vmin=0, vmax=i_max), cmap='magma')
    ax2.set_xlabel("Cosine, $\\nu$", fontsize=12)
    ax2.set_ylabel("Depth, $z$", fontsize=12)
    ax2.set_xlim(-1.0, 1.0)
    ax2.set_ylim(z_init[0], z_init[-1])
    ax2.set_xticks(np.arange(-1.0, 1.1, 0.2))
    ax2.set_yticks(np.arange(z_init[0], z_init[-1] + 0.1, 0.5))
    ax2.invert_yaxis()
    ax2.set_box_aspect(1)
    ax2.set_title("(b)", y=-0.2)

    ax3 = fig.add_subplot(gs[0, 4])
    cb = fig.colorbar(im1, cax=ax3, use_gridspec=True)
    named = {
        'res' : 'Intensity, $I$',
        'sol' : 'Intensity, $I$',
        'rel' : 'Error, $\\delta$',
        'err' : 'Error, $SE$',
        'time' : 'Time, [sec]',
    }
    cb.set_label(named[name], size=12)
    ax3.set_box_aspect(20)

    fig.tight_layout()
    # plt.show()
    plt.savefig(f'./examples/{EXPT_NAME}/plots/test_{name}.png', dpi=300)
    plt.close()

def plot_graphics(df: pd.DataFrame, name: str):
    os.makedirs(f"./examples/{EXPT_NAME}/plots", exist_ok=True)

    groups = df.groupby(['z', 'nu'])

    fig = plt.figure("floating", figsize=(16, 4))

    for (z, nu), group in groups:
        group = group.sort_values('count')
        plt.plot(group['count'], group[f'{name}'], 
                marker='o', 
                linestyle='-', 
                label=f'$z={z:.2f}, \\nu={nu:.1f}$')

    plt.xticks(np.arange(1, 21))
    plt.xlim(0.5, 20.5)

    plt.xlabel("Threads", fontsize=12)
    plt.ylabel("Time, [sec]", fontsize=12)
    plt.legend(title="Parameters", loc='best', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)

    fig.tight_layout()
    # plt.show()
    plt.savefig(f'./examples/{EXPT_NAME}/plots/bench_{name}.png', dpi=300)
    plt.close()

z_init = np.array([ 0.0, 2.0, 5.0, 6.0 ])
z_test, nu_test = get_test_data(z_init)
write_test_data(z_test, nu_test)
run_method("test")
write_bench_data(z_test, nu_test)
run_method("bench")

df = pd.read_csv(f"./examples/{EXPT_NAME}/data/test.out", skipinitialspace=True)
plot_heatmaps(df, z_init, 'res')
plot_heatmaps(df, z_init, 'sol')
plot_heatmaps(df, z_init, 'rel')
plot_heatmaps(df, z_init, 'err')
plot_heatmaps(df, z_init, 'time')

df = pd.read_csv(f"./examples/{EXPT_NAME}/data/bench.out", skipinitialspace=True)
plot_graphics(df, "time1")
plot_graphics(df, "time2")
