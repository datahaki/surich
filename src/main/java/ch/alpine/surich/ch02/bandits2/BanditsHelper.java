// code by jph
package ch.alpine.surich.ch02.bandits2;

import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.subare.api.SmallModel;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.tensor.sca.Chop;

enum BanditsHelper {
  ;
  static DiscreteQsa getOptimalQsa(SmallModel standardModel) {
    return ActionValueIteration.solve(standardModel, Chop._04);
  }
}
