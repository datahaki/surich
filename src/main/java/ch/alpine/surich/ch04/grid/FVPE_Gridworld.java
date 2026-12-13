// code by jph
package ch.alpine.surich.ch04.grid;

import ch.alpine.subare.mc.FirstVisitPolicyEvaluation;
import ch.alpine.subare.pol.EquiprobablePolicy;
import ch.alpine.subare.pol.Policy;
import ch.alpine.subare.util.DiscreteUtils;
import ch.alpine.subare.util.ExploringStarts;
import ch.alpine.subare.val.DiscreteVs;
import ch.alpine.tensor.io.DecimalForm;

/** Example 4.1, p.82
 * Figure 4.1, p.83
 * 
 * {0, 0} 0
 * {0, 1} -18.3
 * {0, 2} -27.5
 * {0, 3} -28.3
 * {1, 0} -17.4
 * {1, 1} -22.0
 * {1, 2} -25.0
 * {1, 3} -22.5
 * {2, 0} -22.7
 * {2, 1} -23.7
 * {2, 2} -21.1
 * {2, 3} -16.2
 * {3, 0} -26.1
 * {3, 1} -21.5
 * {3, 2} -13.1
 * {3, 3} 0 */
enum FVPE_Gridworld {
  ;
  static void main() {
    Ch04Gridworld gridworld = new Ch04Gridworld();
    FirstVisitPolicyEvaluation fvpe = new FirstVisitPolicyEvaluation( //
        gridworld, null);
    Policy policy = EquiprobablePolicy.create(gridworld);
    ExploringStarts.batch(gridworld, policy, fvpe);
    DiscreteVs vs = fvpe.vs();
    DiscreteUtils.print(vs, DecimalForm._1);
  }
}
