package ch.alpine.surich.dql;

import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.tensor.sca.Chop;

enum StaticHelper {
  ;
  public static final DiscreteQsa TEN_GRID_SOLVE = //
      ActionValueIteration.solve(new TenGrid(), Chop._03);
}
