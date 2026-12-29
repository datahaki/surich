// code by jph
package ch.alpine.surich.d.grid4;

import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.tensor.sca.Chop;

enum GridworldHelper {
  ;
  static DiscreteQsa getOptimalQsa(Ch04Gridworld gridworld) {
    return ActionValueIteration.solve(gridworld, Chop._04);
  }
}
