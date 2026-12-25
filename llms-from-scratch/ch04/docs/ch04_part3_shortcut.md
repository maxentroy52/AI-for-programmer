你指出得对，我那句话说得不够精确。“loss 的梯度能直接回到更早的层”指的是**对更早层输入或参数的梯度**，不是对当前层参数 \(w\) 的梯度。

在这个例子里：

\[
y=x+wx,\qquad L=\tfrac12(y-t)^2,\qquad \delta=\frac{\partial L}{\partial y}
\]

- 对当前层参数 \(w\)：

\[
\frac{\partial L}{\partial w}=\delta x
\]

这是 loss 对 \(w\) 的梯度。shortcut 不会给它额外加一项，因为 shortcut 路径里没有 \(w\)。

- 对输入 \(x\)：

\[
\frac{\partial L}{\partial x}=\delta(1+w)
\]

其中 \(1\) 来自 shortcut，\(w\) 来自变换支路 \(wx\)。这个 \(\partial L/\partial x\) 会继续传给更早的层；如果 \(x\) 是前一层的输出，那么它也会参与计算前一层参数的梯度。

所以，shortcut 的梯度优势确实体现在**对输入的梯度更容易传递**，并进而帮助前面层的参数收到梯度。它不直接增强当前层 \(w\) 的梯度。