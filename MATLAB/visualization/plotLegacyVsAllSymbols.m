% Compare selected-symbol and full-grid Doppler integration.
% Use the latest CPI and common display settings to isolate the integration difference.
function plotLegacyVsAllSymbols(latestResult,opts)
    r=latestResult.rangeAxis_m;
    show=r>=opts.displayRange_m(1) & r<=opts.displayRange_m(2);
    a=latestResult.RangeDopplerLegacy(:,show);
    b=latestResult.RangeDopplerTapered(:,show);
    commonRef=max([abs(a(:));abs(b(:));realmin]);
    dbLabel='dB relative to shared peak';
    if strcmpi(opts.waterfallColorReference,'absolute')
        commonRef=1; dbLabel='Absolute correlation magnitude (dB)';
    end
    dbA=20*log10(max(abs(a),realmin)/commonRef);                     % Convert amplitude magnitude to decibels.
    dbB=20*log10(max(abs(b),realmin)/commonRef);                     % Convert amplitude magnitude to decibels.
    figure('Name','Doppler comparison - selected vs all active DL symbols');
    subplot(1,2,1);
    imagesc(r(show),latestResult.dopplerHz,dbA);axis xy;
    xlim(opts.displayRange_m);caxis(opts.waterfallColorRange_dB);
    colorbar;title(sprintf('%d selected symbols (pre-CLEAN)', ...
        latestResult.nValidSelectedSlots));
    xlabel('Range (m)');ylabel('Doppler (Hz)');
    subplot(1,2,2);
    imagesc(r(show),latestResult.dopplerHz,dbB);axis xy;
    xlim(opts.displayRange_m);caxis(opts.waterfallColorRange_dB);
    colorbar;title(sprintf('%d DL symbols (pre-CLEAN)', ...
        latestResult.nRDObservations));
    xlabel('Range (m)');ylabel('Doppler (Hz)');
    colormap(opts.waterfallColormap);
    figure('Name','Selected vs all active DL - maximum over Doppler');
    pA=max(abs(a),[],1);
    pB=max(abs(b),[],1);
    plot(r(show),20*log10(max(pA,realmin)/commonRef), ...
        'LineWidth',1.5);hold on;
    plot(r(show),20*log10(max(pB,realmin)/commonRef), ...
        'LineWidth',1.5);
    grid on;xlim(opts.displayRange_m);
    xlabel('Monostatic-equivalent range (m)');
    ylabel(dbLabel);
    title(sprintf('Maximum over Doppler (pre-CLEAN; Mode %d)', ...
        1+double(~latestResult.removeCP)+double(latestResult.L>0)));
    legend(sprintf('%d selected symbols',latestResult.nValidSelectedSlots), ...
        sprintf('%d DL symbols', ...
        latestResult.nRDObservations),'Location','best');
    fprintf('Pre-CLEAN RD peak ratio all-symbol/legacy = %+.3f dB.\n', ...
        20*log10(max(abs(b(:)))/max(max(abs(a(:))),realmin)));
end
