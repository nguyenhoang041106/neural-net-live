# Neural net from scratch

A neural network that learns while you watch, in one browser page that works offline. The network, the forward pass and the backpropagation are written by hand in plain JavaScript. There is no machine learning library anywhere in the page.

**Assumptions made while building** (reasons in [docs/decisions.md](docs/decisions.md)):

- The page is opened on a computer in a current version of Chrome, Edge, Firefox or Safari. It adapts to a phone.
- One page file is more useful than a site: it opens by double-clicking and needs no server.
- About 95% on handwritten digits after a minute at most is worth more here than the last few per cent after an hour.
- The page is in English and has one dark look, because glowing neurons need a dark ground.

![A drawn 3 on its way through the net; the small pictures show what each neuron of the first layer looks for](docs/digits.png)

*Drawn by the page's own code in a test, without the rest of the page.*

## Try it

Open `neural-net.html` by double-clicking. Nothing is installed and the page never uses the network.

1. Press **Start learning**. The net sees 10,000 handwritten digits per round and is tested on 2,000 it never learns from.
2. Draw a digit in the square on the right. The net answers while you draw.
3. Press **One step** to follow a single training step slowly: forward, compare, back, change.
4. Choose **XOR** or **Two spirals** at the top and watch the border grow around the points.

## What is on the page

| Part | What it shows |
| --- | --- |
| What the net is thinking | Every neuron with its value, and the strongest weights between the layers. Blue is positive, red negative. Press a neuron, or use the arrow keys, to look inside. |
| Draw a digit, The square | The pad for your own digits, or the points and what the net would say at every place, with how sure it is of each answer |
| How it is getting on | Right answers and loss, for training and unseen examples, also as a table |
| Inside a neuron | Its sum, bias and value, its weights as a picture, the digits that excite it most, its strongest connections |
| What it has understood | Its surest mistakes, a table of mix-ups, and pictures it dreams up for each digit |
| The net | Presets, up to 5 hidden layers of up to 128 neurons, 4 activations, 3 learning methods, size of a step, examples per step, weight decay |
| Save net, Open net | Keeps a trained net as a file |
| Test the backpropagation | Compares the calculated slopes with measured ones, on the net as it is |

![In slow motion the error runs back through the net; the rings show how much each neuron had to do with it](docs/backpropagation.png)

![The two spirals: each neuron shows its own view of the square](docs/spirals.png)

## How well it learns

Measured with the page's own code on the 2,000 unseen digits, two runs each.

| Preset | After 1 round | After 10 rounds |
| --- | --- | --- |
| Usual, 48 and 24 neurons | 90%, 90% | 95.4%, 96.2% |
| Large, 128 and 64 neurons | 90%, 91% | 96.3%, 96.8% |
| No hidden layer | 86%, 87% | 89.6%, 90.1% |
| As in the 1980s | 89%, 89% | 93.1%, 93.9% |
| Deep and narrow | 77%, 69% | 89.2%, 88.8% |

A round of the usual net took 0.6 seconds of computing. In the page it takes longer, because the page also draws.

## How it was checked

- After 25 training steps of a small net (3 inputs, layers of 5 and 4, 3 answers), every weight and bias agrees with JAX and Optax to nine decimals, for four activations, three learning methods and weight decay (`tools/reference.py`).
- The calculated slopes agree with slopes measured by nudging the weights.
- The digits in the page are the MNIST digits, by fingerprints made from the original files with NumPy.
- scikit-learn trained the same net on the same digits to about the same accuracy.
- Ten digits drawn as pen strokes, in many sizes and slants, go through the drawing pad and are read.
- Two fresh reviewers tried to break the finished page. They found no mistake in the maths, but some twenty weak spots around it; those are fixed and have tests.
- The whole page runs in tests: every button, preset and chart, saving and opening, wrong files, and training that blows up.

**Not checked:** the page has not been opened in a real browser. The tests run it in jsdom, which has no layout, and the layout was looked at with a document renderer at computer and phone widths. How smooth it runs and how drawing with a mouse or finger feels has to be tried.

## What is simplified

- Only fully connected layers. Good image readers also use layers that look at small patches.
- 10,000 of MNIST's 60,000 training digits and 2,000 of its 10,000 test digits, with 16 shades of grey.
- The loss chart leaves out the highest twentieth of its values, so a wild start is cut off at the top. The table has all numbers.
- At most 420 lines are drawn between two layers, though all weights are used.
- It learns on the page's main thread, in short slices between two pictures, so it stops while the tab is hidden. With the largest nets one step takes longer than a slice and the picture is less smooth.
- A saved net holds the weights and settings, not the memory of Adam or Momentum. Learning goes on from a file with a slightly different path.
- The net only knows digits: anything else you draw is called a digit too.

## For developers

Needs Node 22 or newer, only for building and testing.

```
npm install
npm test
npm run build
```

`src/net` is the network and knows nothing of the page. `src/data` holds the examples, `src/draw` turns pen strokes into 28 by 28 dots, `src/view` draws, `src/app` is the page. `node tools/pictures.mjs` draws the pictures above. [docs/how-it-works.md](docs/how-it-works.md) explains the ideas and the code.

## Licence and data

MIT, see `LICENSE`. The digits come from the MNIST database by Yann LeCun, Corinna Cortes and Christopher J.C. Burges.
