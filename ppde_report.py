"""
ppde_report.py -- Aggregation of the results, LaTeX tables (booktabs), PDF figures and a PDF report.

All tables report the mean +- standard deviation over the explained instances (all seeds pooled),
and fractions in percent.  Each table is written as a stand-alone `table` environment that can be
\\input in the paper; `build_report` gathers them in a small LaTeX document compiled to PDF.
"""

import os
import subprocess
import numpy as np
import pandas as pd

METHODS = [("l0_", r"$\lambda=0$"), ("lhat_", r"$\hat\lambda$"),
           ("owa_0.5_0.5_", r"OWA $(\frac12,\frac12)$"), ("owa_0.75_0.25_", r"OWA $(\frac34,\frac14)$"),
           ("owa_1_0_", r"OWA $(1,0)$")]
PLAIN = {"l0_": "lambda=0", "lhat_": "lambda_hat", "owa_0.5_0.5_": "OWA(1/2,1/2)",
         "owa_0.75_0.25_": "OWA(3/4,1/4)", "owa_1_0_": "OWA(1,0)"}
DATASET_TEX = {"demo": "{\\sf Demo}", "compas": "{\\sf COMPAS}", "adult": "{\\sf Adult}",
               "bank": "{\\sf Bank}", "heart": "{\\sf Heart}", "placement": "{\\sf Placement}",
               "spambase": "{\\sf Spambase}"}


# --------------------------------------------------------------------- helpers
def _num(s):
    return pd.to_numeric(s.map(lambda v: np.nan if v is None else float(v)), errors="coerce")


def mean_std(df, col):
    if col not in df.columns:
        return np.nan, np.nan, 0
    v = _num(df[col]).dropna()
    if len(v) == 0:
        return np.nan, np.nan, 0
    return float(v.mean()), float(v.std(ddof=0)), len(v)


def fmt(df, col, digits=3, pct=False, std=True):
    m, s, n = mean_std(df, col)
    if n == 0:
        return "--"
    if pct:
        return "%.0f" % (100 * m)
    if abs(m) >= 10 ** 4 or (0 < abs(m) < 10 ** -digits):
        txt = "%.2e" % m
    else:
        txt = "%.*f" % (digits, m)
    if std and n > 1:
        txt += r" {\scriptsize$\pm$%s}" % (("%.2e" % s) if (0 < s < 10 ** -digits or s >= 10 ** 4) else "%.*f" % (digits, s))
    return txt


def tex_escape(s):
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"),
                 ("$", r"\$"), ("<=", r"$\le$"), (">", r"$>$")):
        s = s.replace(a, b)
    return s


def write_table(path, caption, label, header, rows, colspec=None, note=None):
    colspec = colspec or "l" + "c" * (len(header) - 1)
    lines = [r"\begin{table}[t]", r"\centering", r"\caption{%s}" % caption, r"\label{%s}" % label,
             r"\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{%s}" % colspec, r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        lines.append(r"\midrule" if r == "MID" else " & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines.append(r"\\[2pt]{\scriptsize %s}" % note)
    lines.append(r"\end{table}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path


def explained(df):
    return df[df["skipped"].isna()] if "skipped" in df.columns else df


# ------------------------------------------------------------- per-dataset tables
def table_regime(df, path, ds):
    d = explained(df)
    lam_pos = d[_num(d["lambda_star"]) > 0] if "lambda_star" in d else d.iloc[0:0]
    header = ["Measure", "Value"]
    rows = [["Explained instances", str(len(d))],
            [r"Booleans $n$", fmt(d, "n_bool", 0)],
            [r"$|I|$", fmt(d, "I_size", 1)], [r"$|\Fc|$", fmt(d, "Fc_size", 1)],
            [r"$\Delta_x$", fmt(d, "Delta")],
            [r"$\lambda^*=0$ (\%)", fmt(d, "lambda_star_zero", pct=True)],
            [r"$\log_{10}\lambda^*$ (when $\lambda^*>0$)", fmt(lam_pos, "log10_lambda_star", 2)],
            [r"$\log_{10}\rho$ at $\hat\lambda$", fmt(lam_pos, "log10_rho", 2)],
            [r"Differs from $\lambda=0$, $\lambda\in(0,\hat\lambda]$ (\%)", fmt(d, "differs_from_lambda0", pct=True)],
            [r"Differs from $\lambda=0$, heuristic sweep (\%)", fmt(d, "differs_from_lambda0_heuristic", pct=True)],
            [r"$|\Paretotilde|$", fmt(d, "pfe_size", 2)],
            [r"Lorenz-undominated in $\Paretotilde$", fmt(d, "pfe_lorenz_size", 2)],
            [r"$\cbar$ covered by PFE: min", fmt(d, "pfe_cbar_min")],
            [r"$\cbar$ covered by PFE: max", fmt(d, "pfe_cbar_max")],
            ["Time per instance (s)", fmt(d, "time_total", 2)]]
    return write_table(path, "Regime of the guarantees and PFE on %s (mean $\\pm$ std over instances)." % DATASET_TEX.get(ds, ds),
                       "tab:regime-%s" % ds, header, rows, "lc")


def table_quality(df, path, ds):
    d = explained(df)
    header = ["Method", r"$\cbar$", r"$\mubar/\cbar$", r"$\mubar_k/\cbar$", r"$\delta_0$ Mk.", r"$\delta_0$ Ca.",
              r"Inf.\,\%", r"$\log_{10}$ratio $\{\emptyset,I\}$", r"$\log_{10}$ratio all", r"$\hat\epsilon_{MC}$", r"Valid\,\%"]
    rows = []
    for pre, name in METHODS:
        d2 = d.copy()
        if pre + "markov" in d2:
            d2["_mk"] = 1 - _num(d2[pre + "markov"])
        if pre + "cantelli" in d2:
            d2["_ca"] = 1 - _num(d2[pre + "cantelli"])
        rows.append([name, fmt(d2, pre + "cbar"), fmt(d2, pre + "ratio_mu_c", 2), fmt(d2, pre + "ratio_muk_c", 2),
                     fmt(d2, "_mk"), fmt(d2, "_ca"), fmt(d2, pre + "informative", pct=True),
                     fmt(d2, pre + "log10_ratio_cert_ext", 1), fmt(d2, pre + "log10_ratio_cert_all", 1),
                     fmt(d2, pre + "mc_err"), fmt(d2, pre + "cert_holds", pct=True)])
    note = (r"$\delta_0$: certified level $1-\hat\epsilon$ (Markov, Cantelli); Inf.: informative certificates; "
            r"ratio: $G(S)/\mathrm{LB}_{\mathcal X}$; Valid: Clopper--Pearson lower bound below the certificate.")
    return write_table(path, "Certified quality of the explanations on %s ($k$ fixed)." % DATASET_TEX.get(ds, ds),
                       "tab:quality-%s" % ds, header, rows, note=note)


def table_ablations(df, path, ds):
    d = explained(df)
    rows = [[r"Margin weights", r"$\delta_0$", fmt(d, "l0_delta0")],
            [r"Confidence weights~\cite{bouniaecml2026kpseudoprobable}", r"$\delta_0$", fmt(d, "conf_delta0")],
            [r"Margin weights", r"Inf.\,\%", fmt(d, "l0_informative", pct=True)],
            [r"Confidence weights", r"Inf.\,\%", fmt(d, "conf_informative", pct=True)],
            [r"Margin weights", r"$\cbar$", fmt(d, "l0_cbar")],
            [r"Confidence weights", r"$\cbar$", fmt(d, "conf_cbar")],
            "MID",
            [r"$\lambda=0$", r"$\cbar$", fmt(d, "l0_cbar")],
            [r"$\lambda=\hat\lambda$", r"$\cbar$", fmt(d, "lhat_cbar")],
            "MID"]
    for th, tag in (((0.5, 0.5), "owa_0.5_0.5_"), ((0.75, 0.25), "owa_0.75_0.25_"), ((1, 0), "owa_1_0_")):
        rows.append([r"Single WGD run", r"$F_{(%g,%g)}$" % th, fmt(d, tag + "single_G")])
        rows.append([r"PFE + \textsc{OWA-Select}", r"$F_{(%g,%g)}$" % th, fmt(d, tag + "G")])
    rows += ["MID",
             [r"$\theta=(\frac12,\frac12)$", _max_label(d), _max_col(d, "owa_0.5_0.5_")],
             [r"$\theta=(1,0)$", _max_label(d), _max_col(d, "owa_1_0_")],
             "MID",
             [r"Plain WGD", "evaluations", fmt(d, "n_eval_wgd_plain", 0)],
             [r"Lazy WGD", "evaluations", fmt(d, "n_eval_wgd_lazy", 0)],
             [r"Plain WGD", "time (s)", fmt(d, "time_wgd_plain", 3)],
             [r"Lazy WGD", "time (s)", fmt(d, "time_wgd_lazy", 3)],
             [r"Lazy = plain", r"\%", fmt(d, "lazy_same_value", pct=True)]]
    return write_table(path, "Gain of each component of \\PPdE{} on %s." % DATASET_TEX.get(ds, ds),
                       "tab:ablation-%s" % ds, ["Variant", "Measure", "Value"], rows, "llc")


def _max_label(d):
    k_norm = "owa_norm" in d.columns and (d["owa_norm"] == "k").any()
    return r"$\max(\mubar_k,\cbar)$" if k_norm else r"$\max(\mubar,\cbar)$"


def _max_col(d, pre):
    if pre + "max" in d:                     # value stored by run_instance (normalization used by OWA)
        return fmt(d, pre + "max")
    if pre + "mubar" not in d:
        return "--"
    d2 = pd.DataFrame({"x": np.maximum(_num(d[pre + "mubar"]), _num(d[pre + "cbar"]))})
    return fmt(d2, "x")


def table_gsd(df, path, ds, taus=(0, 0.25, 0.5, 0.75, 1), J=3):
    d = explained(df)
    if "gsd_1_cbar" not in d.columns:
        return None
    header = [r"$\tau$"] + [r"$|S\cap I_%d|$" % l for l in range(1, J + 1)] + [r"$\cbar$", r"$\mubar$", r"$\delta_0$",
                                                                            r"$\lambda^*_\tau=0$ (\%)"]
    rows = []
    for tau in taus:
        t = "gsd_%g_" % tau
        rows.append(["%g" % tau] + [fmt(d, t + "n_I%d" % l, 2) for l in range(1, J + 1)] +
                    [fmt(d, t + "cbar"), fmt(d, t + "mubar"), fmt(d, t + "delta0"), fmt(d, t + "lambda_star_zero", pct=True)])
    return write_table(path, "GSD on %s: composition of the explanation per stratum ($I_1$ least, $I_%d$ most preferred)."
                       % (DATASET_TEX.get(ds, ds), J), "tab:gsd-%s" % ds, header, rows)


def table_scalability(dfs, path, ds):
    """dfs: dict (m, depth) -> DataFrame of run_dataset."""
    header = [r"$m$", "depth", r"$|I|$", r"$|\Fc|$", r"$\lambda^*=0$ (\%)", "evals PFE", "time PFE (s)", "time total (s)"]
    rows = []
    for (m, dep), df in sorted(dfs.items()):
        d = explained(df)
        rows.append([str(m), str(dep), fmt(d, "I_size", 1), fmt(d, "Fc_size", 1), fmt(d, "lambda_star_zero", pct=True),
                     fmt(d, "n_eval_pfe", 0), fmt(d, "time_pfe", 2), fmt(d, "time_total", 2)])
    return write_table(path, "Scalability on %s." % DATASET_TEX.get(ds, ds), "tab:scal-%s" % ds, header, rows)


def table_single(detail, path, ds, idx):
    header = ["Method", "Explanation", r"$\mubar$", r"$\cbar$", r"$\delta_0$", r"$\hat\epsilon_{MC}$ [95\% CI]"]
    rows = []
    for e in detail["explanations"]:
        lits = r"\begin{tabular}[t]{@{}l@{}}" + r"\\".join(tex_escape(l) for l in e["literals"]) + r"\end{tabular}"
        meth = {"lambda=0": r"$\lambda=0$", "lambda_hat": r"$\hat\lambda$"}.get(e["method"], tex_escape(e["method"]))
        rows.append([meth, lits, "%.4f" % e["mubar"], "%.4f" % e["cbar"], "%.3f" % e["delta0"],
                     "%.3f [%.3f, %.3f]" % (e["mc_err"], e["mc_low"], e["mc_high"])])
    cap = ("Explanations of test instance %d of %s ($|I|=%d$, $|\\Fc|=%d/%d$, $\\Delta_x=%.2f$, $\\lambda^*%s$)."
           % (idx, DATASET_TEX.get(ds, ds), detail["I_size"], detail["Fc_size"], detail["m"], detail["Delta"],
              "=0" if detail["lambda_star_zero"] else "=%.2e" % detail["lambda_star"]))
    return write_table(path, cap, "tab:single-%s" % ds, header, rows, "llcccc")


def table_datasets(results, path):
    """results: dict dataset -> DataFrame (main runs).  One row per dataset."""
    header = ["Dataset", "Inst.", r"$|I|$", r"$\lambda^*=0$\,\%", r"$|\Paretotilde|$", r"$\cbar$ ($\lambda=0$)",
              r"$\cbar$ (OWA $(1,0)$)", r"$\delta_0$ ($\lambda=0$)", r"$\delta_0$ (OWA $(1,0)$)", r"Valid\,\%", "Time (s)"]
    rows = []
    for ds, df in results.items():
        d = explained(df)
        rows.append([DATASET_TEX.get(ds, ds), str(len(d)), fmt(d, "I_size", 1, std=False),
                     fmt(d, "lambda_star_zero", pct=True), fmt(d, "pfe_size", 2), fmt(d, "l0_cbar"), fmt(d, "owa_1_0_cbar"),
                     fmt(d, "l0_delta0"), fmt(d, "owa_1_0_delta0"), fmt(d, "owa_1_0_cert_holds", pct=True),
                     fmt(d, "time_total", 2, std=False)])
    return write_table(path, "Summary over the datasets (mean $\\pm$ std over instances).", "tab:datasets",
                       header, rows)


# ------------------------------------------------------------------- figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "figure.dpi": 150, "pdf.fonttype": 42})
    return plt


def fig_single_frontier(detail, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    out = detail["outputs"]
    ax.scatter([c for _, _, c, _ in out], [mu for _, mu, _, _ in out], s=12, c="0.7", label="WGD outputs")
    fr = sorted(detail["frontier"], key=lambda t: t[1])
    ax.plot([c for _, c in fr], [mu for mu, _ in fr], "o-", ms=4, color="C0", label=r"$\tilde{\mathcal{P}}$")
    for e, mk in zip(detail["explanations"], "sDv^<"):
        ax.scatter([e["cbar"]], [e["mubar"]], marker=mk, s=30, zorder=3, label=e["method"])
    ax.set_xlabel(r"$\bar c(S)$")
    ax.set_ylabel(r"$\bar\mu(S)$")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_delta0(df, path):
    plt = _plt()
    d = explained(df)
    data, labels = [], []
    for pre, name in METHODS:
        if pre + "delta0" in d:
            data.append(_num(d[pre + "delta0"]).dropna().to_numpy())
            labels.append(PLAIN[pre])
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=20, fontsize=6)
    ax.set_ylabel(r"certified level $\delta_0$")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_cost_tradeoff(df, path):
    """Mean (cbar, mubar) of each method, with standard deviations."""
    plt = _plt()
    d = explained(df)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for pre, name in METHODS:
        if pre + "cbar" not in d:
            continue
        c, mu = _num(d[pre + "cbar"]), _num(d[pre + "mubar"])
        ax.errorbar(c.mean(), mu.mean(), xerr=c.std(ddof=0), yerr=mu.std(ddof=0), fmt="o", ms=4, capsize=2, label=PLAIN[pre])
    ax.set_xlabel(r"$\bar c(S)$")
    ax.set_ylabel(r"$\bar\mu(S)$")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_scalability(dfs, path):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3))
    depths = sorted({dep for _, dep in dfs})
    for dep in depths:
        ms = sorted(m for m, d2 in dfs if d2 == dep)
        t = [_num(explained(dfs[(m, dep)])["time_total"]).mean() for m in ms]
        e = [_num(explained(dfs[(m, dep)])["n_eval_pfe"]).mean() for m in ms]
        axes[0].plot(ms, t, "o-", ms=3, label="depth %d" % dep)
        axes[1].plot(ms, e, "o-", ms=3, label="depth %d" % dep)
    for ax, yl in zip(axes, ("time per instance (s)", r"evaluations of $\bar\mu$ (PFE)")):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("number of trees $m$")
        ax.set_ylabel(yl)
        ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


# ------------------------------------------------------------------- report
PREAMBLE = r"""\documentclass[a4paper,10pt]{article}
\usepackage[margin=2cm]{geometry}
\usepackage{booktabs,amsmath,amssymb,graphicx}
\makeatletter\renewcommand{\fps@figure}{htbp}\makeatother
\newcommand{\PPdE}{PP$\delta$E}
\newcommand{\Fc}{F_c}
\newcommand{\mubar}{\bar\mu}
\newcommand{\cbar}{\bar c}
\newcommand{\Paretotilde}{\tilde{\mathcal P}}
\renewcommand{\cite}[1]{[#1]}
\begin{document}
"""


def build_report(out_dir, title, tables, figures, compile_pdf=True):
    """Write out_dir/report.tex (\\input of the tables, figures included) and compile it to PDF
    with latexmk or pdflatex if available.  Returns the path of the PDF (or of the .tex)."""
    body = [PREAMBLE, r"\section*{%s}" % tex_escape(title)]
    for t in tables:
        if t:
            body.append(r"\input{%s}" % os.path.basename(t))
    for f in figures:
        if f:
            w = "0.95" if "scal" in os.path.basename(f) else "0.48"
            body.append(r"\begin{figure}[h]\centering\includegraphics[width=%s\textwidth]{%s}\caption{%s}\end{figure}"
                        % (w, os.path.basename(f), tex_escape(os.path.splitext(os.path.basename(f))[0])))
    body.append(r"\end{document}")
    tex = os.path.join(out_dir, "report.tex")
    with open(tex, "w") as fh:
        fh.write("\n\n".join(body) + "\n")
    if not compile_pdf:
        return tex
    for cmd in (["latexmk", "-pdf", "-interaction=nonstopmode", "-quiet", "report.tex"],
                ["pdflatex", "-interaction=nonstopmode", "report.tex"]):
        try:
            subprocess.run(cmd, cwd=out_dir, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300, check=True)
            return os.path.join(out_dir, "report.pdf")
        except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
            continue
    print("LaTeX not found or failed: compile %s yourself" % tex)
    return tex
