// code by jph
package ch.alpine.subfit.demo;

import java.awt.Graphics;
import java.awt.Rectangle;
import java.util.List;
import java.util.function.Supplier;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.ListDiscretePlot;
import ch.alpine.bridge.fig.plt.ListLinePlot;
import ch.alpine.bridge.fig.plt.ListPlot;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.subfit.BaseNetDemo;
import ch.alpine.subfit.ErrorType;
import ch.alpine.subfit.NetModelData;
import ch.alpine.subfit.NetTrainComponent;
import ch.alpine.subfit.NetTrainComponentSupplier;
import ch.alpine.subfit.OptLinearChain;
import ch.alpine.subnet.lay.MaskedLayerV;
import ch.alpine.subnet.lay.NetChain;
import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.subnet.lay.str.Flatten1Layer;
import ch.alpine.subnet.los.SquaredErrorLoss;
import ch.alpine.subnet.mod.NetModel;
import ch.alpine.subnet.run.TrainingData;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Subdivide;
import ch.alpine.tensor.api.ScalarTensorFunction;
import ch.alpine.tensor.api.ScalarUnaryOperator;
import ch.alpine.tensor.itp.BSplineFunctionString;
import ch.alpine.tensor.itp.LinearInterpolation;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;
import ch.alpine.tensor.pdf.d.BernoulliDistribution;
import ch.alpine.tensor.red.Times;
import ch.alpine.tensor.sca.Clip;
import ch.alpine.tensor.sca.Clips;

@ReflectionMarker
class Interp1MaskedDemo extends BaseNetDemo {
  @ReflectionMarker
  static class InnerComponentSupplier extends NetTrainComponentSupplier {
    public static final Clip DOMAIN = Clips.absoluteOne();
    public Integer variability = 5;
    public Integer n = 10;
    public Integer samples = 30;
    public Scalar p_remove = RealScalar.of(0.05);
    public Integer showIndex = 0;
    public final OptLinearChain optLinearChain = new OptLinearChain();
    public ErrorType errorType = ErrorType.SQUARED;

    @Override
    public InnerComponent get() {
      return new InnerComponent();
    }

    class InnerComponent extends NetTrainComponent implements Supplier<TrainingData> {
      final TrainingData validateData;

      public InnerComponent() {
        super(seed);
        validateData = get();
      }

      @Override
      public TrainingData get() {
        IO.println("HERE");
        Distribution distribution = BernoulliDistribution.of(p_remove);
        Tensor xdata = Tensors.reserve(samples);
        Tensor ydata = Tensors.reserve(samples);
        for (int c = 0; c < samples; ++c) {
          Tensor disY = RandomVariate.of(NormalDistribution.standard(), randomGenerator, variability);
          ScalarTensorFunction stf = BSplineFunctionString.of(3, disY);
          ScalarUnaryOperator lin = LinearInterpolation.of(Clips.positive(variability - 1));
          ScalarUnaryOperator truth = s -> (Scalar) stf.apply(lin.apply(DOMAIN.rescale(s)));
          Tensor xval = Subdivide.intermediate_increasing(DOMAIN, n);
          Tensor yval = xval.maps(truth);
          Tensor mask = RandomVariate.of(distribution, randomGenerator, n);
          Tensor X1 = Times.of(yval, mask.maps(RealScalar.ONE::subtract));
          Tensor xsam = Tensors.of(X1, mask);
          xdata.append(xsam);
          ydata.append(yval);
        }
        return new TrainingData(xdata, ydata);
      };

      @Override
      public NetModelData createNetModelData() {
        NetLayer ffn = optLinearChain.create(n + n, n);
        NetLayer netLayer = NetChain.join(new Flatten1Layer(), ffn);
        MaskedLayerV maskedLayer = new MaskedLayerV(netLayer, SquaredErrorLoss.INSTANCE);
        NetModel netModel = new NetModel(maskedLayer, maskedLayer.lossFunction());
        return new NetModelData(netModel, this);
      }

      @Override
      protected void paintComponent(Graphics graphics, NetModel netModel) {
        NetLayer netLayer = netModel.netLayer();
        List<Rectangle> list = rectangles(1);
        int i = Math.floorMod(showIndex, samples);
        Tensor X = validateData.xdata().get(i);
        Tensor T = validateData.ydata().get(i);
        Tensor Y = netLayer.forward(X);
        int n = Y.length();
        Tensor xval = Subdivide.intermediate_increasing(DOMAIN, n);
        Show show = new Show("interpolation");
        show.add(ListPlot.of(xval, X.ref(0)));
        show.add(ListDiscretePlot.of(xval, X.ref(1)));
        show.add(ListLinePlot.of(xval, Y));
        show.add(ListLinePlot.of(xval, T));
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
    new Interp1MaskedDemo().runStandalone();
  }
}
