// code by jph
package ch.alpine.surich.ag;

import java.util.List;
import java.util.concurrent.ThreadLocalRandom;

import ch.alpine.subare.math.RobustArgMax;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;

public abstract class FairArgAgent extends Agent {
  protected abstract Tensor getQVector();

  @Override
  public final int protected_takeAction() {
    List<Integer> list = RobustArgMax.DEFAULT.list(getQVector());
    if (1 < list.size()) {
      int index = Scalars.intValueExact(getCount());
      if (index < openingSequence.size())
        return openingSequence.get(index);
      notifyAboutRandomizedDecision();
    }
    return list.get(ThreadLocalRandom.current().nextInt(list.size()));
  }
}
