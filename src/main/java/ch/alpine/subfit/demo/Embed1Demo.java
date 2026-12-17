// code by jph
package ch.alpine.subfit.demo;

import java.awt.Graphics;
import java.awt.Rectangle;
import java.util.List;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.ListDiscretePlot;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.subfit.BaseNetDemo;
import ch.alpine.subfit.NetModelData;
import ch.alpine.subfit.NetTrainComponent;
import ch.alpine.subfit.NetTrainComponentSupplier;
import ch.alpine.subfit.OptLinearChain;
import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.subnet.lay.emb.EmbeddingLayer;
import ch.alpine.subnet.lay.str.SingletonLayer;
import ch.alpine.subnet.mod.NetModel;
import ch.alpine.subnet.mod.NetModels;
import ch.alpine.subnet.run.TrainingData;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.Flatten;
import ch.alpine.tensor.alg.Range;
import ch.alpine.tensor.num.Boole;

@ReflectionMarker
class Embed1Demo extends BaseNetDemo {
  @ReflectionMarker
  private static class InnerComponentSupplier extends NetTrainComponentSupplier {
    public Integer max = 30;
    public Integer D = 3;
    public final OptLinearChain optLinearChain = new OptLinearChain();

    @Override
    public NetTrainComponent get() {
      return new InnerComponent();
    }

    class InnerComponent extends NetTrainComponent {
      final TrainingData trainingData;

      public InnerComponent() {
        super(seed);
        Tensor xdata = Range.of(0, max);
        Tensor ydata = xdata.maps(v -> Boole.of(v.number().intValue() % 2 == 0));
        // assignment of random labels to points
        trainingData = new TrainingData(xdata, ydata);
      }

      @Override
      public NetModelData createNetModelData() {
        NetModel netModel = NetModels.logits( //
            new EmbeddingLayer(max, D), //
            optLinearChain.create(D, 1), //
            SingletonLayer.VectorToScalar);
        return new NetModelData(netModel, () -> trainingData);
      }

      @Override
      protected void paintComponent(Graphics graphics, NetModel netModel) {
        NetLayer netLayer = netModel.netLayer();
        List<Rectangle> list = rectangles(1);
        Show show = new Show("even");
        Tensor X = trainingData.xdata();
        Tensor Y = netLayer.forwardBatch(X);
        show.add(ListDiscretePlot.of(Flatten.of(X), Y));
        show.render_autoIndent(graphics, list.get(0));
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
    new Embed1Demo().runStandalone();
  }
}
