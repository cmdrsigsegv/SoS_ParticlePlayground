# Particle Playground

Python code to give you an intuitive feeling for how charged particles behave in magnetic fields.

## Requirements

You will probably need to install `pygame` and `numpy`.

Try:

```
pip install pygame
pip install numpy
```

Otherwise, if you're on a system with multiple Python versions or `pip` isn't found, try:

```
pip3 install pygame numpy
```

or

```
python -m pip install pygame numpy
```

## Running it

Once the dependencies are installed, just run:

```
python particle_playground.py
```

(or `python3 particle_playground.py`, depending on your setup)

A window should pop up -- from there, just play around. There are tabs across the top covering different field configurations, from a simple uniform field up to full 2D turbulence.

## Troubleshooting

- **"No module named pygame/numpy"** -- the `pip install` above didn't target the Python interpreter you're running the script with. Try `python -m pip install pygame numpy` to make sure it installs into the same environment.
- **Window doesn't open / crashes on launch** -- make sure you're not running this over a remote terminal without display access (e.g. plain SSH without X11 forwarding). Run it on your local machine instead.
- **Still stuck** -- come find me and we'll sort it out.
