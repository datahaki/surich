// code by jph
// inspired by Shangtong Zhang
package ch.alpine.surich.ch04.gambler;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.ShowManipulate;
import ch.alpine.bridge.fig.plt.ListLinePlot;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.subare.alg.ValueIteration;
import ch.alpine.subare.pol.Policies;
import ch.alpine.subare.pol.Policy;
import ch.alpine.subare.pol.PolicyType;
import ch.alpine.subare.util.DiscreteUtils;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.subare.val.DiscreteValueFunctions;
import ch.alpine.subare.val.DiscreteVs;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.sca.Chop;
import ch.alpine.tensor.sca.N;

/** Shangtong Zhang states that using double precision in python
 * "due to tie and precision, can't reproduce the optimal policy in book"
 * 
 * Unlike stated in the book, there is not a unique optimal policy but many
 * using symbolic expressions we can reproduce the policy in book and
 * all other optimal actions
 * 
 * chapter 4, example 3 */
@ReflectionMarker
class VI_Gambler extends ShowManipulate {
  @Override
  public Show getShow() {
    GamblerModel gamblerModel = GamblerModel.createDefault();
    DiscreteQsa ref = GamblerHelper.getOptimalQsa(gamblerModel);
    ValueIteration vi = new ValueIteration(gamblerModel);
    vi.untilBelow(Chop._20);
    final DiscreteVs vs = vi.vs();
    final DiscreteVs vr = DiscreteUtils.createVs(gamblerModel, ref);
    Scalar diff = DiscreteValueFunctions.distance(vs, vr);
    System.out.println("error=" + N.DOUBLE.apply(diff));
    Policy policy = PolicyType.GREEDY.bestEquiprobable(gamblerModel, ref, null);
    Policies.print(policy, gamblerModel.allStates());
    Show show = new Show();
    show.add(ListLinePlot.of(vi.tableBuilder().getColumns(0, 1)));
    return show;
  }

  static void main() {
    new VI_Gambler().runStandalone();
  }
}
