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



