// code by jph
// inspired by Shangtong Zhang
package ch.alpine.surich.ch04.grid;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.ShowManipulate;
import ch.alpine.bridge.fig.plt.ImagePlot;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.subare.alg.ValueIteration;
import ch.alpine.subare.pol.Policies;
import ch.alpine.subare.pol.Policy;
import ch.alpine.subare.pol.PolicyType;
import ch.alpine.subare.util.DiscreteUtils;
import ch.alpine.subare.val.DiscreteValueFunctions;
import ch.alpine.surich.util.gfx.StateRasters;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.img.ImageResize;
import ch.alpine.tensor.io.ImageFormat;
import ch.alpine.tensor.sca.Chop;

/** solving grid world
 * gives the value function for the optimal policy equivalent to
 * shortest path to terminal state
 *
 * Example 4.1, p.82
 * 
 * {0, 0} 0
 * {0, 1} -1
 * {0, 2} -2
 * {0, 3} -3
 * {1, 0} -1
 * {1, 1} -2
 * {1, 2} -3
 * {1, 3} -2
 * {2, 0} -2
 * {2, 1} -3
 * {2, 2} -2
 * {2, 3} -1
 * {3, 0} -3
 * {3, 1} -2
 * {3, 2} -1
 * {3, 3} 0 */
@ReflectionMarker
class VI_Gridworld extends ShowManipulate {
  @Override
  public Show getShow() {
    Ch04Gridworld gridworld = new Ch04Gridworld();
    GridworldRaster gridworldStateRaster = new GridworldRaster(gridworld);
    ValueIteration vi = new ValueIteration(gridworld);
    vi.untilBelow(Chop._04);
    DiscreteUtils.print(vi.vs());
    Policy policy = PolicyType.GREEDY.bestEquiprobable(gridworld, vi.vs(), null);
    Policies.print(policy, gridworld.allStates());
    Tensor tensor = StateRasters.vs(gridworldStateRaster, DiscreteValueFunctions.rescaled(vi.vs()));
    Show show = new Show();
    show.add(ImagePlot.of(ImageFormat.of(tensor), ImageResize.DEGREE_0));
    return show;
  }

  static void main() {
    new VI_Gridworld().runStandalone();
  }
}
