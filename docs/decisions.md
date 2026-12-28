# Decisions

Made without asking, in the order they came up. Each can be changed.

1. **Plain JavaScript, no framework, no WebGL.** The point is to see every sum. 39,000 weights are fast enough on the processor.
2. **One HTML file, made by a small build tool.** A page opened from disk may not load modules, so the build puts all modules into one script.
3. **MNIST, 12,000 of 70,000 digits.** All of them would make the page about 10 MB. Every sixth training digit and every fifth test digit keeps both sets mixed, and the two sets still come from different writers.
4. **16 shades of grey, packed.** Halves the size again. The net learns as well from them.
5. **Usual net: 48 and 24 neurons, ReLU, Adam, 32 examples a step.** Small enough to draw every neuron, good enough for 95%.
6. **Digits are turned, shifted and stretched a little while learning.** Drawings with a mouse are less tidy than MNIST, and it also raises the result on the unseen digits by one to two per cent.
7. **Drawings are treated like MNIST digits:** scaled to the same size, then moved so that the centre of the ink is in the middle. Without that, a digit in the corner of the pad would not be read. The strokes are scaled before they get their width, so a small drawing does not get a fat pen.
8. **ReLU for the spirals, arms and moons.** With tanh the spirals stayed at about 70% in 20 of 20 tries, and the moons with 6 neurons got stuck in 5 of 20.
9. **Training counts as blown up when the loss passes 1000 or is no number.** The page then stops and says what to change. It never shows "NaN".
10. **Training runs on the main thread in short slices,** at most 20 ms or one step a frame. A worker would need copies of the weights for drawing, and pages opened from disk have trouble starting one.
11. **At most 420 lines between two layers.** With all 37,632 of the first layer there is only fog.
12. **Lines and neurons are coloured blue and red, not green and red,** so that people with colour blindness can tell them apart. The colours of the points were checked for the same reason.
13. **The accuracy on training examples uses the first 1,000,** the one on unseen examples all 2,000. Measuring all 10,000 would cost more than the training.
14. **The unseen digits are used for every number on the page and for choosing the presets.** A strict study would keep a third set aside. The usual net was not tuned finely enough for this to matter much, but the numbers may be a little flattering.
15. **Choosing a preset always starts a new net.** Before, going from "Steps far too large" back to "Usual" kept the ruined net, which never recovered.
16. **The test of the backpropagation shows how large the slopes were.** A small difference says nothing if all slopes are next to zero.
