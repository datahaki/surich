// code by jph
package ch.alpine.surich.ch06.walk;

import ch.alpine.subare.mc.MonteCarloExploringStarts;
import ch.alpine.subare.pol.EGreedyPolicy;
import ch.alpine.subare.pol.EquiprobablePolicy;
import ch.alpine.subare.pol.Policies;
import ch.alpine.subare.pol.PolicyType;
import ch.alpine.subare.pol.StateActionCounter;
import ch.alpine.subare.util.DiscreteStateActionCounter;
import ch.alpine.subare.util.DiscreteUtils;
import ch.alpine.subare.util.ExploringStarts;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.tensor.io.DecimalForm;

/** <pre>
 * {0, 0} 0
 * {1, 0} 0.24
 * {2, 0} 0.41
 * {3, 0} 0.54
 * {4, 0} 0.74
 * {5, 0} 0.87
 * {6, 0} 0
 * </pre> */
enum MCES_Randomwalk {
  ;
  static void main() {
    Randomwalk randomwalk = new Randomwalk(5);
    MonteCarloExploringStarts mces = new MonteCarloExploringStarts(randomwalk);
    StateActionCounter sac = new DiscreteStateActionCounter();
    EGreedyPolicy policy = (EGreedyPolicy) PolicyType.EGREEDY.bestEquiprobable(randomwalk, mces.qsa(), sac);
    int batches = 1000;
    for (int count = 0; count < batches; ++count) {
      if (count == 0) {
        boolean equals = Policies.equals(randomwalk, policy, EquiprobablePolicy.create(randomwalk));
        if (!equals)
          throw new RuntimeException();
      }
      ExploringStarts.batch(randomwalk, policy, mces);
    }
    DiscreteQsa qsa = mces.qsa();
    DiscreteUtils.print(qsa, DecimalForm._2);
  }
}
