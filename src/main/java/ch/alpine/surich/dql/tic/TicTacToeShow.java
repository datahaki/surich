// code by jph
package ch.alpine.surich.dql.tic;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.ShowManipulate;
import ch.alpine.bridge.fig.plt.ListPlot;
import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.Range;
import ch.alpine.tensor.sca.Chop;

class TicTacToeShow extends ShowManipulate {
  private final DiscreteQsa optionalQsa;

  public TicTacToeShow() {
    TicTacToe ticTacToe = new TicTacToe();
    optionalQsa = ActionValueIteration.solve(ticTacToe, Chop._03);
  }

  @Override
  protected Show getShow() {
    Tensor values = optionalQsa.values();
    Show show = new Show();
    show.add(ListPlot.of(Range.of(0, values.length()), values));
    return show;
  }

  static void main() {
    new TicTacToeShow().runStandalone();
  }
}
