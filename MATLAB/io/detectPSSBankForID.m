% Search frequency hypotheses for a known PSS identity.
% Return the best normalized match to the acquisition or tracking state machine.
function [loc,bestFreqIndex,bestMetric,bestRatio,found]= ...
    detectPSSBankForID(x,templatesByFrequency,minMetric,minRatio)
    bestMetric=-inf;bestFreqIndex=1;loc=1;bestRatio=0;
    for k=1:numel(templatesByFrequency)
        [p,m,r,ok]=detectKnownPSS( ...
            x,templatesByFrequency{k},minMetric,minRatio);
        if ok && m>bestMetric
            loc=p;bestFreqIndex=k;bestMetric=m;bestRatio=r;
        end
    end
    found=isfinite(bestMetric) && bestMetric>=minMetric;             % Select entries that are neither NaN nor infinite.
    if ~found,bestMetric=0;end
end

% Score the matched-filter peak for one template.
% Return normalized correlation and peak-to-median measures to the bank search.
function [loc,metric,ratio,found]=detectKnownPSS(x,templ,minMetric,minRatio)
    c=pssMatchedFilter(x,templ);                                     % Compute the valid matched-filter sequence for this frequency hypothesis.
    [peak,loc]=max(abs(c));                                          % Find the strongest magnitude and its local sample position.
    seg=double(x(loc:loc+numel(templ)-1));                           % Extract the observed sample window under the selected template.
    metric=double(peak)/max(sqrt(sum(abs(seg).^2)),eps);             % Normalize the peak by the observed window energy norm.
    background=median(abs(c));                                       % Use the median matched-filter magnitude as a robust background.
    ratio=double(peak)/max(double(background),eps);                  % Compare the peak against the median background.
    found=isfinite(metric) && metric>=minMetric && ratio>=minRatio;  % Require a finite normalized score and both acceptance thresholds.
end

% Evaluate valid matched-filter positions using FFT convolution.
% The caller tests the peak against the local reference energy.
function correlation=pssMatchedFilter(signal,template)
    x=double(signal(:));h=conj(flipud(double(template(:))));         % Build a column signal and reversed conjugate matched-filter kernel.
    L=2^nextpow2(numel(x)+numel(h)-1);                               % Pad FFT convolution to cover the full linear support.
    result=ifft(fft(x,L).*fft(h,L));                                 % Evaluate linear convolution using the frequency-domain product.
    correlation=result(numel(h):numel(x));                           % Keep only complete template-overlap positions.
end
