// code by jph
package ch.alpine.summit;

import java.util.random.RandomGenerator;

import ch.alpine.subnet.run.TrainingData;

public interface TrainingDataCreator {
  TrainingData createTrainingData(RandomGenerator randomGenerator);
}
