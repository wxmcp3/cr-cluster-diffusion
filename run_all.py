"""Regenerate every figure of the manuscript and the SI.

Usage:
    python run_all.py              # all matplotlib figures
    python run_all.py --with-pptx  # also build the editable Figure-1 PPTX
Outputs land in output/.
"""
import os, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
JOBS = [
    ('fig1_method_schematic.py',  ['fig1_method_schematic.png']),
    ('fig2_reliability.py',       ['fig2_reliability.png']),
    ('fig3_and_figS3.py',         ['fig3_bfgs_efficiency.png',
                                   'figS3_relaxation_shift.png']),
    ('fig4_and_figS4.py',         ['fig4_energy_distributions.png',
                                   'figS4_refinement_ceiling.png']),
    ('fig5_structures.py',        ['fig5_structures.png']),
    ('fig6_fig7_fig8.py',         ['fig6_sampler_comparison.png',
                                   'fig7_holdout.png',
                                   'fig8_n17_exception.png']),
    ('fig9_dft_validation.py',    ['fig9_dft_validation.png']),
    ('figS1_training_curves.py',  ['figS1_training_curves.png']),
    ('figS2_training_data.py',    ['figS2_training_data.png']),
    ('figS5_finetuning_loss.py',  ['figS5_finetuning_loss.png']),
]
if '--with-pptx' in sys.argv:
    JOBS.append(('fig1_method_schematic_pptx.py',
                 ['fig1_method_schematic.pptx']))

os.makedirs(os.path.join(ROOT, 'output'), exist_ok=True)
fails = []
for script, outs in JOBS:
    t0 = time.time()
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'scripts', script)],
                       capture_output=True, text=True,
                       encoding='utf-8', errors='replace')
    ok = (r.returncode == 0) and all(
        os.path.exists(os.path.join(ROOT, 'output', o)) for o in outs)
    print(f'[{"OK " if ok else "FAIL"}] {script:32s} {time.time()-t0:5.1f}s')
    if not ok:
        fails.append(script)
        print(r.stdout[-800:]); print(r.stderr[-1200:])
print()
print('All figures regenerated.' if not fails else f'FAILED: {fails}')
sys.exit(1 if fails else 0)
