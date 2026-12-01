% Render raw, tapered and final range-Doppler maps.
% Use a shared display reference and optionally a 3-D surface without altering the data.
function plotStage9Doppler(latestResult,opts)
    displayRange_m=opts.displayRange_m;                              % Requested search and display range in metres.
    waterfallColorRange_dB=opts.waterfallColorRange_dB;              % Shared lower and upper display limits in dB.
    waterfallColorReference=opts.waterfallColorReference;            % Choose peak-relative or absolute display units.
    waterfallColormap=opts.waterfallColormap;                        % Select the range-Doppler display palette.
    show3DWaterfall=opts.show3DWaterfall;                            % Enable the optional three-dimensional display.
    waterfall3DStage=opts.waterfall3DStage;                          % Select which estimator is shown in 3-D.
    waterfall3DRangeStride=opts.waterfall3DRangeStride;              % Display every specified range-bin step.
    waterfall3DDopplerStride=opts.waterfall3DDopplerStride;          % Display every specified Doppler-bin step.
    waterfall3DView=opts.waterfall3DView;                            % Surface-view azimuth and elevation in degrees.
    dopplerWindow=opts.dopplerWindow;                                % Slow-time window selection.
    enableDopplerClean=opts.enableDopplerClean;                      % Enable the waveform-aware iterative estimator.
    rangeAxis_m=latestResult.rangeAxis_m;                            % Convert delay samples to monostatic-equivalent metres.
    dopplerHz=latestResult.dopplerHz;                                % Centered Doppler frequency axis in hertz.
    RangeDopplerRect=latestResult.RangeDopplerRect;                  % Rectangular slow-time baseline Doppler transform.
    RangeDopplerTapered=latestResult.RangeDopplerTapered;            % Weighted full-grid baseline Doppler transform.
    RangeDoppler=latestResult.RangeDoppler;                          % Final map, with CLEAN applied if enabled.
    show=(rangeAxis_m>=displayRange_m(1)) & ...
         (rangeAxis_m<=displayRange_m(2));
    figure('Name','Latest CPI - range Doppler: comparison');

    % Convert complex-map magnitudes to a common decibel scale.
    % The same reference and limits are applied to all displayed methods.
    dbRaw=20*log10(abs(RangeDopplerRect(:,show))+eps);               % Convert amplitude magnitude to decibels.
    dbTaper=20*log10(abs(RangeDopplerTapered(:,show))+eps);          % Convert amplitude magnitude to decibels.
    dbFinal=20*log10(abs(RangeDoppler(:,show))+eps);                 % Convert amplitude magnitude to decibels.
    assert(isnumeric(waterfallColorRange_dB) && ...                  % Reject incompatible inputs or dimensions.
        numel(waterfallColorRange_dB)==2 && ...
        all(isfinite(waterfallColorRange_dB)) && ...
        waterfallColorRange_dB(2)>waterfallColorRange_dB(1), ...
        'waterfallColorRange_dB must be [lower upper] with lower < upper');
    commonMax=max(dbRaw(:));
    switch lower(waterfallColorReference)                            % Select the requested processing or display option.
        case 'peak'
            dbRaw=dbRaw-commonMax;
            dbTaper=dbTaper-commonMax;
            dbFinal=dbFinal-commonMax;
            colorLabel='Magnitude (dB relative to no-taper peak)';
        case 'absolute'
            colorLabel='20log10 magnitude (dB)';
        otherwise
            error('waterfallColorReference must be peak or absolute');
    end
    commonCLim=waterfallColorRange_dB;                               % Shared lower and upper display limits in dB.
    figureHandle=gcf;
    subplot(1,3,1);
    imagesc(rangeAxis_m(show),dopplerHz,dbRaw);
    axis xy; xlim(displayRange_m); caxis(commonCLim);
    cb=colorbar; ylabel(cb,colorLabel); title('No Doppler taper');
    xlabel('Range (m)');ylabel('Doppler (Hz)');
    subplot(1,3,2);
    imagesc(rangeAxis_m(show),dopplerHz,dbTaper);
    axis xy; xlim(displayRange_m); caxis(commonCLim);
    cb=colorbar; ylabel(cb,colorLabel);
    title(['Slow-time ' dopplerWindow]);
    xlabel('Range (m)');ylabel('Doppler (Hz)');
    subplot(1,3,3);
    imagesc(rangeAxis_m(show),dopplerHz,dbFinal);
    axis xy; xlim(displayRange_m); caxis(commonCLim);
    cb=colorbar; ylabel(cb,colorLabel);
    if enableDopplerClean, title('Waveform-aware D-CLEAN');
    else, title('Doppler taper only'); end
    xlabel('Range (m)');ylabel('Doppler (Hz)');
    colormap(figureHandle,waterfallColormap);
    fprintf('Waterfall display: reference=%s, color limits=[%.1f %.1f] dB.\n', ...
        waterfallColorReference,commonCLim(1),commonCLim(2));

    % Draw an optional decimated 3-D surface.
    % Clipping and strides affect only display samples, not the underlying maps.
    if show3DWaterfall
        assert(isscalar(waterfall3DRangeStride) && ...               % Reject incompatible inputs or dimensions.
            waterfall3DRangeStride>=1 && ...
            waterfall3DRangeStride==floor(waterfall3DRangeStride) && ...
            isscalar(waterfall3DDopplerStride) && ...
            waterfall3DDopplerStride>=1 && ...
            waterfall3DDopplerStride==floor(waterfall3DDopplerStride), ...
            '3-D waterfall strides must be positive integers');
        switch lower(waterfall3DStage)                               % Select the requested processing or display option.
            case 'raw'
                surfaceDb=dbRaw;
                stageTitle='No Doppler taper';
            case 'tapered'
                surfaceDb=dbTaper;
                stageTitle=['Slow-time ' dopplerWindow];
            case 'clean'
                surfaceDb=dbFinal;
                if enableDopplerClean
                    stageTitle='Waveform-aware D-CLEAN';
                else
                    stageTitle='Doppler taper (CLEAN disabled)';
                end
            otherwise
                error('waterfall3DStage must be raw, tapered or clean');
        end
        rIdx=1:waterfall3DRangeStride:nnz(show);                     % Count nonzero or eligible entries.
        dIdx=1:waterfall3DDopplerStride:numel(dopplerHz);
        surfaceShown=min(max(surfaceDb(dIdx,rIdx),commonCLim(1)), ...
            commonCLim(2));
        figure('Name','Latest CPI - 3D range-Doppler waterfall');
        shownRange=rangeAxis_m(show);
        surf(shownRange(rIdx),dopplerHz(dIdx), ...
            surfaceShown,'EdgeColor','none');
        shading interp;
        colormap(waterfallColormap);
        caxis(commonCLim);
        zlim(commonCLim);
        xlim(displayRange_m);
        ylim([min(dopplerHz) max(dopplerHz)]);
        view(waterfall3DView(1),waterfall3DView(2));
        grid on;
        xlabel('Monostatic-equivalent range (m)');
        ylabel('Doppler (Hz)');
        zlabel(colorLabel);
        cb=colorbar; ylabel(cb,colorLabel);
        title(['3-D range-Doppler waterfall: ' stageTitle]);
    end
end
