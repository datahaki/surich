// code by jph
// inspired by Shangtong Zhang
package ch.alpine.surich.ch03.grid;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.ShowManipulate;
import ch.alpine.bridge.fig.plt.ListLinePlot;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.subare.alg.IterativePolicyEvaluation;
import ch.alpine.subare.pol.EquiprobablePolicy;
import ch.alpine.subare.util.DiscreteUtils;
import ch.alpine.tensor.io.DecimalForm;
import ch.alpine.tensor.sca.Chop;

/** produces results on p.64-65:
 * 
 * {0, 0} 3.3
 * {0, 1} 8.8
 * {0, 2} 4.4
 * {0, 3} 5.3
 * {0, 4} 1.5
 * {1, 0} 1.5
 * {1, 1} 3.0
 * {1, 2} 2.3
 * {1, 3} 1.9
 * {1, 4} 0.5
 * {2, 0} 0.1
 * {2, 1} 0.7
 * {2, 2} 0.7
 * {2, 3} 0.4
 * {2, 4} -0.4
 * {3, 0} -1.0
 * {3, 1} -0.4
 * {3, 2} -0.4
 * {3, 3} -0.6
 * {3, 4} -1.2
 * {4, 0} -1.9
 * {4, 1} -1.3
 * {4, 2} -1.2
 * {4, 3} -1.4
 * {4, 4} -2.0 */
@ReflectionMarker
class IPE_Gridworld extends ShowManipulate {
  @Override
  public Show getShow() {
    Ch03Gridworld gridworld = new Ch03Gridworld();
    IterativePolicyEvaluation ipe = new IterativePolicyEvaluation( //
        gridworld, EquiprobablePolicy.create(gridworld));
    ipe.until(Chop._04);
    DiscreteUtils.print(ipe.vs(), DecimalForm._1);
    Show show = new Show();
    show.add(ListLinePlot.of(ipe.tableBuilder().getTable()));
    return show;
  }

  static void main() {
    new IPE_Gridworld().runStandalone();
  }
}
