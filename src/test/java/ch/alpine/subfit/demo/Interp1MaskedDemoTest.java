package ch.alpine.subfit.demo;

import java.util.function.Supplier;

import org.junit.jupiter.api.Test;

import ch.alpine.subfit.NetModelData;
import ch.alpine.subfit.NetTrainComponent;
import ch.alpine.subnet.run.TrainingData;
import ch.alpine.tensor.Tensor;

class Interp1MaskedDemoTest {
  @Test
  void test() {
    NetTrainComponent netTrainComponent = new Interp1MaskedDemo().createNetTrainComponent();
    NetModelData netModelData = netTrainComponent.createNetModelData();
    Supplier<TrainingData> supplier = netModelData.supplier_trainingData();
    TrainingData trainingData = supplier.get();
    Tensor xdata = trainingData.xdata();
    IO.println(xdata.get(0));
  }
}
