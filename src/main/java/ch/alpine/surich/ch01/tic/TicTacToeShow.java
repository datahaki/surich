// code by jph
package ch.alpine.surich.ch01.tic;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.ShowManipulate;
import ch.alpine.bridge.fig.plt.ListPlot;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.Range;
import ch.alpine.tensor.sca.Chop;

@ReflectionMarker
class TicTacToeShow extends ShowManipulate {
  private final DiscreteQsa discreteQsa;

  public TicTacToeShow() {
    TicTacToe ticTacToe = new TicTacToe();
    discreteQsa = ActionValueIteration.solve(ticTacToe, Chop._03);
  }

  @Override
  protected Show getShow() {
    Tensor values = discreteQsa.values();
    Show show = new Show();
    show.add(ListPlot.of(Range.of(0, values.length()), values));
    return show;
  }

  static void main() {
    new TicTacToeShow().runStandalone();
  }
}
