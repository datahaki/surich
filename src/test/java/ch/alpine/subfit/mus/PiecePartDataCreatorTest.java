// code by jph
package ch.alpine.subfit.mus;

import java.util.List;
import java.util.Random;

import org.junit.jupiter.api.Test;

import ch.alpine.subnet.run.TrainingData;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.io.MatrixForm;

class PiecePartDataCreatorTest {
  @Test
  void test() {
    PiecePartDataCreator piecePartDataCreator = new PiecePartDataCreator();
    TrainingData trainingData = piecePartDataCreator.createTrainingData(new Random());
    List<Integer> xdims = Dimensions.of(trainingData.xdata());
    IO.println(xdims);
    List<Integer> ydims = Dimensions.of(trainingData.ydata());
    IO.println(ydims);
    int i = 0;
    IO.println("X=");
    IO.println(MatrixForm.of(trainingData.xdata().ref(i)));
    IO.println("---");
    IO.println("T=");
    IO.println(MatrixForm.of(Tensors.of(trainingData.ydata().ref(i))));
  }
}
