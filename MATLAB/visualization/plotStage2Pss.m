% Visualize PSS timing and detection quality.
% Use the acquisition history to diagnose CPI alignment before interpreting radar maps.
function plotStage2Pss(pssHistory,Fs)
    good=[pssHistory.detected];
    figure(1); clf; set(gcf,'Name','PSS-based CPI anchoring', ...
        'NumberTitle','on');
    tiledlayout(2,1);
    nexttile;plot([pssHistory(good).pssSample]/Fs, ...
        [pssHistory(good).metric],'.-');grid on;
    xlabel('Recording time (s)');ylabel('Normalized PSS match');
    nexttile;
    if numel(pssHistory)>1
        valid=good & isfinite([pssHistory.predictedSample]);         % Select entries that are neither NaN nor infinite.
        plot([pssHistory(valid).pssSample]/Fs, ...
            [pssHistory(valid).timingErrorSamples],'.-');grid on;
    end
    xlabel('Recording time (s)');ylabel('PSS prediction error (samples)');
end
