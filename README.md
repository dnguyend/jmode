# jmode
jax-manifold ode.

# Installation:
Basic jax/flax installation. To have a clean installation probably just create a new virtual environment and install the packages in the .requirements.txt in the main directory.
If you use jax in a neural network env they most likely are already installed. If not maybe create a fresh environment with conda 
then go to a directory, say *mydir*, where you want to install jmode, clone it
```bash
git clone https://github.com/dnguyend/jmode.git
```
Then go to the mydir directory type

```bash
pip install -r requirements.txt
```
to install the required support packages. Note we are not installing jmode itself.

Example notebooks are in `examples/`, including `examples/neural_ipca/neural_ipca.ipynb`. From the repository root, start Jupyter with the checkout on `PYTHONPATH`.

```bash
PYTHONPATH="$PWD" jupyter notebook
```
This will run the notebook as a server - on the screen you will see something like 
```
To access the server, open this file in a browser:
        file:/home/dnguyen/.local/share/jupyter/runtime/jpserver-103052-open.html
Or copy and paste one of these URLs:
        http://localhost:8888/tree?token=dd80615cf62a6369b448534d92ed0477f85e27be6c833789
        http://127.0.0.1:8888/tree?token=dd80615cf62a6369b448534d92ed0477f85e27be6c833789
```
The specific http will be on your screen. Copy and paste that link to your browser then start running the note book.

* When you first run, create smaller Y and C matrices by changing the value of n_ins, n_fea and n_state.
*  Also in the training loop put a smaller value to your train_steps - currently set to 1000.
* Just run cell by cell. The next to last blook will take much time as it trains the model.

## Reproduce the paper experiments

From the repository root, after installing the requirements, run

```bash
python scripts/reproduce_paper.py --smoke
python scripts/reproduce_paper.py --full
```

The smoke run exercises each workflow with smaller cases and fewer updates, and writes to `output/paper_smoke/`.
The full run writes to `output/paper/` and uses double precision on JAX's CPU backend.
It runs the RK4 linkage fits, the RK4 and implicit-midpoint accuracy sweep, the three Section 7 SLSQP fits and two timing cases, and the Neural IPCA experiments.
The IPCA panel is regenerated from the included design statistics and generating checkpoint using the recorded Gaussian noise scale and seed.

Find the PDF figures and LaTeX table fragments in `paper_files/` inside the run directory.
The stage directories contain the numerical results and logs. `manifest.json` records the software versions and identifies the code and inputs.
The full run can take hours. To continue the same run after an interruption, use

```bash
python scripts/reproduce_paper.py --full --resume
```

Use `--output-dir PATH` for another destination and pass the same path when resuming.
A resumed run reuses completed stages, completed linkage accuracy cases, and completed IPCA expanding windows.
An interrupted SLSQP stage reruns from its recorded initial point. Its partial history remains under `.work/`.

The Section 7 presets specify the initial states, frames, and damping vectors.
Case (a) has a cumulative cap of 100 SLSQP iterations. Cases (b) and (c) use the original cap of 10 SLSQP runs, which took one major iteration each in the reported experiments.
A fresh run recomputes the costs and gradients. The archived case (a) resumed after an interruption at iteration 4. The runner starts a fresh fit from the initial damping vector.
Fitted values and the simulated IPCA panel can vary with the numerical environment. Wall times depend on the CPU.



