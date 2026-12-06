// code by jph
package ch.alpine.surich.ch03.grid;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.ListLinePlot;
import ch.alpine.bridge.pro.ShowManipulate;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.subare.alg.Random1StepTabularQPlanning;
import ch.alpine.subare.pol.StepDigest;
import ch.alpine.subare.rate.ConstantLearningRate;
import ch.alpine.subare.util.Infoline;
import ch.alpine.subare.util.TabularSteps;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.api.TensorUnaryOperator;
import ch.alpine.tensor.io.TableBuilder;
import ch.alpine.tensor.sca.Chop;
import ch.alpine.tensor.sca.exp.Log;

@ReflectionMarker
class RSTQP_Gridworld extends ShowManipulate {
  private static final TensorUnaryOperator LOGY = row -> Tensors.of(row.Get(0), Log.FUNCTION.apply(row.Get(1)));

  @Override
  public Show getShow() {
    Ch03Gridworld gridworld = new Ch03Gridworld();
    DiscreteQsa qsa = DiscreteQsa.build(gridworld);
    StepDigest stepDigest = Random1StepTabularQPlanning.of(gridworld, qsa, ConstantLearningRate.one());
    TableBuilder tableBuilder = new TableBuilder();
    DiscreteQsa ref = ActionValueIteration.solve(gridworld, Chop._04);
    for (int index = 0; index < 20; ++index) {
      Infoline infoline = Infoline.of(gridworld, ref, qsa);
      tableBuilder.appendRow(infoline.indexedVector(index));
      TabularSteps.batch(gridworld, stepDigest);
      if (infoline.isLossfree())
        break;
    }
    Show show = new Show();
    show.add(ListLinePlot.of(TensorMap.of(LOGY, tableBuilder.getColumns(0, 1)))).setLabel("error");
    show.add(ListLinePlot.of(TensorMap.of(LOGY, tableBuilder.getColumns(0, 2)))).setLabel("loss");
    return show;
  }

  static void main() {
    new RSTQP_Gridworld().runStandalone();
  }
}
