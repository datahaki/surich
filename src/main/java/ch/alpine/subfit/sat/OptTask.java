// code by jph
package ch.alpine.subfit.sat;

import java.util.random.RandomGenerator;

import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.subnet.run.TrainingData;

@ReflectionMarker
class OptTask implements TrainingDataCreator {
  public AttentionTask attentionData = AttentionTask.FOLLOWING;
  public Integer samples = 100;
  public Integer v = 9;
  public Integer length = 8;

  @Override
  public TrainingData createTrainingData(RandomGenerator randomGenerator) {
    return attentionData.next(length, v, randomGenerator, samples);
  }

  public int queryIndex() {
    return attentionData.queryIndex(length);
  }

  public int numClasses() {
    return attentionData.numClasses(length, v);
  }
}
