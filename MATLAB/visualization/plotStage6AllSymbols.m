% Compare the range responses of the cancellation and taper branches.
% The latest CPI supplies identical range axes and data for these diagnostics.
function plotStage6AllSymbols(latestResult,opts)
    r=latestResult.rangeAxis_m;
    show=r>=opts.displayRange_m(1) & r<=opts.displayRange_m(2);
    stages={latestResult.RangeDopplerNoDPCRect, ...
        latestResult.RangeDopplerDPC, ...
        latestResult.RangeDopplerDPCBlackman};
    labels={'All DL: no DPC','All DL: DPC only', ...
        'All DL: DPC + Blackman'};
    colors=lines(3);
    profiles=zeros(numel(r),3);                                      % Preallocate a zero-filled array of the required size.
    for k=1:3
        profiles(:,k)=max(abs(stages{k}),[],1).';
    end
    ref=max(max(profiles(show,1)),eps);
    figure('Name','All-symbol range profiles - common no-DPC reference');
    hold on;
    for k=1:3
        db=20*log10(max(profiles(:,k),realmin)/ref);                 % Convert amplitude magnitude to decibels.
        plot(r(show),db(show),'Color',colors(k,:),'LineWidth',1.5);
    end
    grid on;xlim(opts.displayRange_m);
    ylim([-opts.rangeProfileDynamicRange_dB 8]);
    xlabel('Monostatic-equivalent range (m)');
    ylabel('dB relative to all-symbol no-DPC peak');
    title('All eligible DL symbols: maximum over Doppler (pre-CLEAN)');
    legend(labels,'Location','best');
    figure('Name','All-symbol range profiles - own-peak normalization');
    for k=1:3
        subplot(1,3,k);
        db=20*log10(max(profiles(:,k),realmin)/ ...                  % Convert amplitude magnitude to decibels.
            max(max(profiles(show,k)),realmin));
        plot(r(show),db(show),'Color',colors(k,:),'LineWidth',1.2);
        grid on;xlim(opts.displayRange_m);ylim([-90 5]);
        xlabel('Range (m)');ylabel('dB relative to own peak');
        title(labels{k});
    end
    fprintf('All-symbol pre-CLEAN peak levels (no DPC / DPC / Blackman): %s\n', ...
        mat2str(max(profiles(show,:),[],1),5));
end
