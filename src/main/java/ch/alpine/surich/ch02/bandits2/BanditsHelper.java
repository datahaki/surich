// code by jph
package ch.alpine.surich.ch02.bandits2;

import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.tensor.sca.Chop;

enum BanditsHelper {
  ;
  static DiscreteQsa getOptimalQsa(DiscreteModel discreteModel) {
    return ActionValueIteration.solve(discreteModel, Chop._04);
  }
}
