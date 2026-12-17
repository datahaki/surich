// code by jph
package ch.alpine.subfit.dict;

import java.util.random.RandomGenerator;

import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.subfit.BaseNetDemo;
import ch.alpine.subfit.NetModelData;
import ch.alpine.subfit.NetTrainComponent;
import ch.alpine.subfit.NetTrainComponentSupplier;
import ch.alpine.subfit.sat.AttentionTrainComponent;
import ch.alpine.subfit.sat.TrainingDataCreator;
import ch.alpine.subnet.lay.DropoutLayer;
import ch.alpine.subnet.lay.NetChain;
import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.subnet.lay.emb.UnitVectorLayer;
import ch.alpine.subnet.lay.lin.GRULayer;
import ch.alpine.subnet.lay.lin.LinearLayer;
import ch.alpine.subnet.lay.red.ExtractLayer;
import ch.alpine.subnet.mod.NetModel;
import ch.alpine.subnet.mod.NetModels;
import ch.alpine.subnet.reg.NetRegularizations;
import ch.alpine.subnet.run.TrainingData;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;

@ReflectionMarker
class GRUWordsDemo extends BaseNetDemo {
  @ReflectionMarker
  private static class InnerComponentSupplier extends NetTrainComponentSupplier implements TrainingDataCreator {
    public Integer samples = 200;
    public Integer length = 10;
    public Integer v = 8;
    public Integer d_hidden = 16;
    public Scalar dropout_p = RealScalar.of(0.03);
    public Scalar l2 = RealScalar.of(0.03);

    @Override
    public NetTrainComponent get() {
      return new InnerComponent(this);
    }

    @Override
    public TrainingData createTrainingData(RandomGenerator randomGenerator) {
      return TextTrainingData.create(samples, randomGenerator, length, v);
    };

    class InnerComponent extends AttentionTrainComponent {
      public InnerComponent(TrainingDataCreator tdc) {
        super(seed, tdc);
      }

      @Override
      public NetModelData createNetModelData() {
        LinearLayer linearLayer = new LinearLayer(d_hidden, v);
        linearLayer.setRegularization(NetRegularizations.l2(l2));
        NetLayer netLayer = NetChain.join( //
            new UnitVectorLayer(v), //
            new GRULayer(v, d_hidden), //
            new ExtractLayer(length - 1), //
            DropoutLayer.of(dropout_p), //
            linearLayer);
        NetModel netModel = NetModels.softmax_argMax(netLayer);
        return new NetModelData(netModel, this);
      }
    }
  }

  // parameters of supplier are introduced to the gui
  public final NetTrainComponentSupplier supplier = new InnerComponentSupplier();

  @Override
  protected NetTrainComponentSupplier supplier() {
    return supplier;
  }

  static void main() {
    new GRUWordsDemo().runStandalone();
  }
}
