# How it works

## The idea in five sentences

A neural network is a long formula with many numbers in it, the weights. At first they are random, so the answers are nonsense. For each example the program works out how wrong the answer was (the loss) and, for every weight, whether raising it would make the loss larger or smaller. Then it moves every weight a tiny step in the better direction. After some thousand examples the formula reads handwriting.

## Forward

A neuron takes the values of the layer before it, multiplies each by its own weight, adds everything up and adds its bias:

    sum = weight1 × value1 + weight2 × value2 + … + bias
    value = activation(sum)

The activation bends the result. ReLU, for example, keeps positive sums and turns negative ones into 0. Without a bend, any number of layers would be no better than one, because sums of sums are only sums. The preset **No hidden layer** on XOR shows what that means: it never gets past guessing.

The last layer uses softmax. It turns ten sums into ten positive shares that add up to 1, which can be read as "how sure".

In the code: `Network.forward` in `src/net/network.js`.

## The loss

If the right answer got the share p, the loss is −log(p). For p = 1 it is 0. For p = 0.5 it is 0.69, for p = 0.01 it is 4.6. So being sure of something wrong costs a lot.

## Backpropagation

We want the slope of the loss for every single weight: by how much does the loss change if this weight grows a little? Trying it out for 39,106 weights and biases would need tens of thousands of forward passes per example. Backpropagation gets all slopes from one pass backwards, by the chain rule:

1. At the output, the error of each neuron is simply its share minus what it should have been (1 for the right answer, 0 for the others). Softmax and −log fit together so well that everything else cancels.
2. The error of a neuron in an earlier layer is the sum of the errors it fed into, each times the weight in between, times the slope of its own activation. A neuron that ReLU has switched off has slope 0 and gets no blame.
3. The slope for a weight is the error of the neuron it leads to, times the value that came through it.

In the code: `Network.backward`. The page shows it in slow motion under **One step**: magenta rings are the errors, magenta dots carry them back.

**Test the backpropagation** checks it the slow way. It nudges some weights up and down by 0.00001, measures the loss both times and compares. Weights where the nudge pushes a ReLU over its bend are skipped, since the slope jumps there.

## Learning

One example is a poor guide, all 10,000 are slow, so the slopes of 32 examples are averaged (a mini-batch), then the weights move. `src/net/optimiser.js` has three ways to do it:

- **Plain descent:** weight −= step × slope.
- **Momentum:** keeps some of the last movement, so it rolls through small bumps.
- **Adam:** also scales each weight's step by how large its slopes usually are. It needs the least tuning and is the usual one here.

Weights start random, not at zero: with zeros, all neurons of a layer would get the same slopes and stay copies of each other forever. The size of the start numbers depends on the size of the layers (He for ReLU, Glorot for tanh and sigmoid), so signals neither fade nor blow up on the way.

## Reading your drawing

A net knows only what it has seen. MNIST digits are 20 dots tall and centred by their ink, so the drawing is prepared in the same way before the net sees it (`src/draw/strokes.js`). The picture at the left end of the net is exactly what goes in.

During training each digit is also turned, shifted and stretched a little, differently every time. That gives endless new examples from 10,000 digits.

## Why trust it

The same net, with the same start weights and the same examples, was also trained in JAX, a library made by others. After 25 steps every weight agrees to nine decimals. A mistake in the forward pass, the slopes or the optimisers would show there at once.

## Speed

- Most dots of a digit are empty. The first layer lists the dots with ink and skips the others, both forward and backward, which saves about four fifths of the work.
- Weights are in flat `Float64Array`s, layer by layer, so the processor reads them in order.
- The page learns for a set time in every frame and then draws. Measuring on the unseen digits is cut into pieces, so it never stops the picture.

## Questions that may come up in an interview

**Why is the error at the output just "share minus target"?**
The slope of −log(p) for the right answer, through softmax, is p − 1 for the right neuron and p for the others. The terms with division by p cancel.

**Why does XOR need a hidden layer?**
One layer can only draw one straight line through the square. XOR has its classes in opposite corners, and no straight line separates them. The hidden neurons each draw a line, and the next layer combines them.

**What is a dead ReLU neuron?**
Its sum is negative for every example, so its value and its slope are 0 and it never changes again. The preset **Steps far too large** kills most of the net within seconds. Leaky ReLU avoids it by keeping a small slope below zero.

**How do you know that it is not just learning by heart?**
The 2,000 test digits are never trained on, and in MNIST other people wrote them. The orange line is measured on them only.

**Why is 95% not the best possible?**
The net sees dots, not shapes: move a digit a little and it is a different input. Convolutional layers look for the same small pattern everywhere and get above 99% on MNIST. Also, only a sixth of the training data is used.

**Why did you not use a library?**
To understand what the library does. For real work one should use it: it is faster, tested, and derives the slopes by itself.

**What was hard?**
Showing 39,000 weights without fog, keeping the picture smooth while the net learns on the same thread, and preparing drawings so that they look like the digits the net knows.

**Why does the net's own picture of a 3 look like noise?**
Because it only has to tell a 3 from nine other digits, and many patterns no person would draw do that perfectly. It is the same reason why such nets can be fooled by small changes to a picture.
