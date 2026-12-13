// code by jph
package ch.alpine.surich.ch06.walk;

import ch.alpine.bridge.pro.VoidProvider;
import ch.alpine.subare.mc.FirstVisitPolicyEvaluation;
import ch.alpine.subare.pol.EquiprobablePolicy;
import ch.alpine.subare.pol.Policy;
import ch.alpine.subare.util.DiscreteUtils;
import ch.alpine.subare.util.ExploringStarts;
import ch.alpine.subare.val.DiscreteVs;
import ch.alpine.tensor.io.DecimalForm;

/** first visit policy evaluation determines state values v(s)
 * 
 * <pre>
 * 0 0
 * 1 0.16
 * 2 0.30
 * 3 0.47
 * 4 0.64
 * 5 0.84
 * 6 0
 * </pre> */
class FVPE_Randomwalk implements VoidProvider {
  @Override
  public Void runStandalone() {
    Randomwalk randomwalk = new Randomwalk(5);
    FirstVisitPolicyEvaluation fvpe = new FirstVisitPolicyEvaluation( //
        randomwalk, null);
    Policy policy = EquiprobablePolicy.create(randomwalk);
    for (int count = 0; count < 100; ++count)
      ExploringStarts.batch(randomwalk, policy, fvpe);
    DiscreteVs vs = fvpe.vs();
    DiscreteUtils.print(vs, DecimalForm._2);
    return null;
  }

  static void main() {
    new FVPE_Randomwalk().runStandalone();
  }
}
