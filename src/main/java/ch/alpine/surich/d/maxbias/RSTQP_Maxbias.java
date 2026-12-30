// code by jph
package ch.alpine.surich.d.maxbias;

import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.subare.alg.Random1StepTabularQPlanning;
import ch.alpine.subare.rate.DefaultLearningRate;
import ch.alpine.subare.util.ActionValueStatistics;
import ch.alpine.subare.util.DiscreteUtils;
import ch.alpine.subare.util.Infoline;
import ch.alpine.subare.util.TabularSteps;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.subare.val.DiscreteValueFunctions;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.sca.Chop;

enum RSTQP_Maxbias {
  ;
  static void main() {
    Maxbias maxbias = new Maxbias(3);
    DiscreteQsa ref = MaxbiasHelper.getOptimalQsa(maxbias);
    DiscreteQsa qsa = DiscreteQsa.build(maxbias);
    Random1StepTabularQPlanning rstqp = Random1StepTabularQPlanning.of( //
        maxbias, qsa, DefaultLearningRate.of(3, 0.51));
    ActionValueStatistics avs = new ActionValueStatistics(maxbias);
    int batches = 5000;
    for (int index = 0; index < 500; ++index)
      TabularSteps.batch(maxbias, rstqp, avs);
    Infoline.of(maxbias, ref, qsa);
    IO.println("---");
    // FIXME avs instead of null !! WHAT IS THIS
    ActionValueIteration avi = ActionValueIteration.of(maxbias, null);
    avi.untilBelow(Chop._04);
    DiscreteUtils.print(avi.qsa());
    {
      Scalar error = DiscreteValueFunctions.distance(ref, avi.qsa());
      IO.println("avs error=" + error);
    }
  }
}
