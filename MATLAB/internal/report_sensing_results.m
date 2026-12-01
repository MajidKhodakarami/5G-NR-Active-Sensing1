% Report synchronization and completed CPI results.
% The latest receiver output supplies the workspace, figures and quantitative evaluation.
fprintf('\nCompleted %d PSS-aligned CPI(s).\n',frameCount);
if L>0 && exist('pendingPSS','var') && isfinite(pendingPSS) && ...
        pendingPSS-pssOffsetFromFrameStart+cpiSamples-1<=totalSamplesRead && ...
        pendingPSS-pssOffsetFromFrameStart+cpiSamples-1+L>totalSamplesRead
    warning('Final CPI skipped: recording lacks the requested %d-sample extension.',L);  % Report the exceptional condition.
end
if ~isempty(pssHistory)
    plotStage2Pss(pssHistory,Fs);
end

% Expose the latest CPI and its processing diagnostics.
% Workspace variables preserve interactive access to matrices and stage outputs.
if isempty(latestResult)
    warning(['No complete CPI produced. Check PSS templates, acquisition ' ...
        'threshold, signal offset and length of recordings.']);
else
    MxRef=latestResult.MxRef; MxEcho=latestResult.MxEcho;            % Reference observations indexed by slot, symbol and sample.
    MxRefZ=latestResult.MxRefZ; MxEchoZ=latestResult.MxEchoZ;
    MxRefSelected=latestResult.MxRefSelected;
    MxEchoSelected=latestResult.MxEchoSelected;
    MxCorr=latestResult.MxCorr; corrGrid=latestResult.corrGrid; ArrRange=latestResult.ArrRange;
    symbolTimes_s=latestResult.symbolTimes_s;                        % True centre timestamp of each observation in seconds.
    dlSymbolMask=latestResult.dlSymbolMask;                          % Boolean eligibility of downlink symbols.
    refLengths=latestResult.refLengths; startIndices=latestResult.startIndices;          % Valid reference lengths, excluding storage padding.
    CPLengths=latestResult.CPLengths;                                % Actual CP length for each grid position.
    eligibleBeforeColumnMask=latestResult.eligibleBeforeColumnMask;  % Retain a mask before manual column exclusions.
    RangeDopplerLegacy=latestResult.RangeDopplerLegacy;
    MxCorrRect=latestResult.MxCorrRect;
    ArrRangeRect=latestResult.ArrRangeRect;
    ArrRangeHann=latestResult.ArrRangeHann;
    ArrRangeNoDPC=latestResult.ArrRangeNoDPC;
    ArrRangeDPC=latestResult.ArrRangeDPC;
    ArrRangeDPCBlackman=latestResult.ArrRangeDPCBlackman;
    MxCorrDPC=latestResult.MxCorrDPC;
    MxCorrDPCBlackman=latestResult.MxCorrDPCBlackman;
    RangeDoppler=latestResult.RangeDoppler;                          % Final map, with CLEAN applied if enabled.
    RangeDopplerTapered=latestResult.RangeDopplerTapered;            % Weighted full-grid baseline Doppler transform.
    RangeDopplerRect=latestResult.RangeDopplerRect;                  % Rectangular slow-time baseline Doppler transform.
    ArrRangeMoving=latestResult.ArrRangeMoving;
    rangeAxis_m=latestResult.rangeAxis_m;                            % Convert delay samples to monostatic-equivalent metres.
    dopplerHz=latestResult.dopplerHz;                                % Centered Doppler frequency axis in hertz.

    fprintf('CPI-wide LS: %d active DL symbols / %d grid positions (%d x %d).\n', ...
        latestResult.nDirectEligible,latestResult.nSymbolPositions, ...
        numSlots,symsPerSlot);
    fprintf('DL symbols per OFDM column: %s\n', ...
        mat2str(sum(latestResult.dlSymbolMask,1)));
    fprintf('CPI-wide coherence %.6f (threshold %.2f): %s.\n', ...
        latestResult.globalDirectCoherence,minDirectPathCoherence, ...
        mat2str(latestResult.cpiDpcGatePassed));
    fprintf('CPI-wide LS coefficient(s): %s\n', ...
        mat2str(latestResult.cpiDirectPathCoefficients,7));
    fprintf('Main RD DPC active for %d/%d eligible DL symbols (enabled=%d).\n', ...
        latestResult.nDirectCancelled,latestResult.nDirectEligible,cancelDirectPath);
    fprintf('Main Stage 6-8 RD: %d time positions, %d active; legacy comparison: %d selected symbols.\n', ...
        latestResult.nSymbolPositions,latestResult.nRDObservations, ...
        numel(latestResult.validRows));
    fprintf('First/last reference-window center: %.6f / %.6f ms.\n', ...
        1e3*latestResult.symbolTimes_s(1),1e3*latestResult.symbolTimes_s(end));
    fprintf('Latest matrix dimensions: MxRef=%s, MxCorr=%s, RD=%s\n', ...
        mat2str(size(MxRef)),mat2str(size(MxCorr)), ...
        mat2str(size(RangeDoppler)));
end

% Render the configured diagnostic figures.
% Plot functions receive the latest result and display options.
if ~isempty(latestResult) && plotLatestResult
    rangePlotOpts=struct( ...                                        % Group related values into named structure fields.
        'displayRange_m',displayRange_m, ...
        'rangeProfileDynamicRange_dB',rangeProfileDynamicRange_dB);
    plotStage6AllSymbols(latestResult,rangePlotOpts);
end

if ~isempty(latestResult) && plotLatestResult
    dopplerPlotOpts=struct( ...                                      % Group related values into named structure fields.
        'displayRange_m',displayRange_m, ...
        'waterfallColorRange_dB',waterfallColorRange_dB, ...
        'waterfallColorReference',waterfallColorReference, ...
        'waterfallColormap',waterfallColormap, ...
        'show3DWaterfall',show3DWaterfall, ...
        'waterfall3DStage',waterfall3DStage, ...
        'waterfall3DRangeStride',waterfall3DRangeStride, ...
        'waterfall3DDopplerStride',waterfall3DDopplerStride, ...
        'waterfall3DView',waterfall3DView, ...
        'dopplerWindow',dopplerWindow, ...
        'enableDopplerClean',enableDopplerClean);
    plotStage9Doppler(latestResult,dopplerPlotOpts);
    plotLegacyVsAllSymbols(latestResult,dopplerPlotOpts);
end

% Evaluate and export the selected methods.
% The comparison results feed CSV, MAT, LaTeX and publication figures.
if runComparisons && ~isempty(latestResult)
    if ~comparisonEveryCPI
        comparisonResult=runSensingComparisons(latestResult,comparisonLatestRef,comparisonLatestEcho,cmpOpts,frameCount);
        comparisonMetricsHistory=comparisonResult.metrics;
        comparisonTruthHistory=comparisonResult.truthMetrics;
    end
    comparisonSummary=summarizeComparison(comparisonMetricsHistory,comparisonTruthHistory);
    disp(comparisonResult.metrics);
    disp(comparisonSummary);
    [paperTargets,paperSummary]=paperComparisonMetrics(comparisonResult);
    disp(paperTargets); disp(paperSummary);
    if ~exist(comparisonOutputDir,'dir'),mkdir(comparisonOutputDir);end
    writetable(paperTargets,fullfile(comparisonOutputDir,'paper_per_target.csv'));       % Export the tabular metrics to a CSV file.
    writetable(paperSummary,fullfile(comparisonOutputDir,'paper_summary.csv'));          % Export the tabular metrics to a CSV file.
    writePaperTable(paperSummary,fullfile(comparisonOutputDir,'simulation_metrics.tex'));
    fprintf('Publication metrics exported to %s\n',comparisonOutputDir);
    if comparisonPlots || ieeeExport
        pub=struct('export',ieeeExport,'font',ieeeFont,'fontSize',ieeeFontSize, ...      % Group related values into named structure fields.
            'profileSize',ieeeProfileSize_cm,'mapSize',ieeeMapSize_cm, ...
            'resolution',ieeeResolution,'folder',fullfile(comparisonOutputDir,'figures'));
        plotSensingComparisons(comparisonResult,displayRange_m,pub);
    end
    if comparisonSave
        if ~exist(comparisonOutputDir,'dir'),mkdir(comparisonOutputDir);end
        save(fullfile(comparisonOutputDir,'comparison_latest.mat'),'comparisonResult','comparisonMetricsHistory','comparisonTruthHistory','comparisonSummary','cmpOpts','-v7.3');            % Store the comparison result and settings in a MAT file.
        writetable(comparisonMetricsHistory,fullfile(comparisonOutputDir,'comparison_metrics.csv'));         % Export the tabular metrics to a CSV file.
        writetable(comparisonSummary,fullfile(comparisonOutputDir,'comparison_summary.csv'));                % Export the tabular metrics to a CSV file.
        if ~isempty(comparisonTruthHistory),writetable(comparisonTruthHistory,fullfile(comparisonOutputDir,'comparison_truth.csv'));end
    end
end
