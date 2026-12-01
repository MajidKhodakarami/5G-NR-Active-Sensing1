% Create figures comparing the three estimators.
% Read the shared comparison result and export publication graphics if enabled.
function plotSensingComparisons(c,limits,pub)
    n=numel(c.maps); names=cell(1,n);                                % Allocate cells for values that may have different sizes.
    for k=1:n,names{k}=[c.methods{k} ' ' c.names{k}];end
    [~,kr]=min(abs(c.rangeAxis_m-c.anchorRange_m));                  % Return the smallest value and its index along the specified axis.
    [~,kf]=min(abs(c.dopplerHz-c.anchorDopplerHz));                  % Return the smallest value and its index along the specified axis.
    fp=ieeeFigure('Literature comparison | common amplitude scale',pub.profileSize);
    tp=tiledlayout(fp,2,1,'TileSpacing','compact','Padding','compact');
    nexttile(tp);hold on;
    for k=1:n
        a=abs(c.maps{k});a(~isfinite(a))=0;                          % Select entries that are neither NaN nor infinite.
        plot(c.rangeAxis_m,20*log10(max(max(a,[],1)/c.commonPeak,eps)),'LineWidth',1.1);
    end
    xlim(limits);grid on;xlabel('Monostatic-equivalent range (m)');ylabel('Magnitude (dB)');
    title('(a) Maximum over Doppler');legend(c.names,'Location','best','Interpreter','none');
    nexttile(tp);hold on;
    for k=1:n,plot(c.dopplerHz,20*log10(max(abs(c.maps{k}(:,kr))/c.commonPeak,eps)),'LineWidth',1.1);end
    grid on;xlabel('Doppler (Hz)');ylabel('Magnitude (dB)');title(sprintf('(b) Doppler cut at %.2f m',c.rangeAxis_m(kr)));
    legend(c.names,'Location','best','Interpreter','none');
    ieeeFinish(fp,pub,'simulation_profiles','vector');
    fm=ieeeFigure('Literature comparison | range-Doppler maps',pub.mapSize);
    tm=tiledlayout(fm,1,n,'TileSpacing','compact','Padding','compact');
    colormap(fm,turbo(256));
    for k=1:n
        ax=nexttile(tm);
        Z=20*log10(max(abs(c.maps{k})/c.commonPeak,eps));            % Convert amplitude magnitude to decibels.
        imagesc(c.rangeAxis_m,c.dopplerHz,Z);axis xy;xlim(limits);caxis([-100 0]);
        xlabel('Range (m)');
        if k==1,ylabel('Doppler (Hz)');else,ax.YTickLabel=[];end
        title(sprintf('(%c)', 'a'+k-1), 'Interpreter','none');
        hold on;
        if c.options.enableCFAR
            [ii,jj]=find(c.detectionMaps{k});
            plot(c.rangeAxis_m(jj),c.dopplerHz(ii),'w.','MarkerSize',3);
        end
    end
    cb=colorbar(ax);cb.Layout.Tile='east';cb.Label.String='Magnitude (dB)';
    ieeeFinish(fm,pub,'simulation_FFT_DClean','vector');
    figure('Name','Benchmark metrics');
    m=c.metrics;subplot(2,2,1);bar(m.PNFR_dB);ylabel('PNFR (dB)');
    set(gca,'XTick',1:n,'XTickLabel',c.names);grid on;
    subplot(2,2,2);bar(m.DopplerPSLR_dB);ylabel('Doppler PSLR (dB)');
    set(gca,'XTick',1:n,'XTickLabel',c.names);grid on;
    subplot(2,2,3);bar(m.DopplerISLR_dB);ylabel('Doppler ISLR (dB)');
    set(gca,'XTick',1:n,'XTickLabel',c.names);grid on;
    subplot(2,2,4);bar(m.EstimatorTime_s);ylabel('Estimator time (s)');
    set(gca,'XTick',1:n,'XTickLabel',c.names);grid on;
    figure('Name','Measured-energy ideal integration gain');
    plot(c.rangeAxis_m,c.idealIntegrationGain_dB,'LineWidth',1.3);grid on;xlim(limits);
    xlabel('Range (m)');ylabel('Ideal full-grid / baseline SNR gain (dB)');
    title('Untapered, independent white surveillance noise model');
    figure('Name','Common range cut at target Doppler');hold on;
    for k=1:n,plot(c.rangeAxis_m,20*log10(max(abs(c.maps{k}(kf,:))/c.commonPeak,eps)),'LineWidth',1.1);end
    xlim(limits);grid on;xlabel('Range (m)');ylabel('dB relative to M1 peak');
    title(sprintf('Range cut at %.3f Hz',c.dopplerHz(kf)));legend(names,'Location','best','Interpreter','none');
end

% Create a publication-sized figure with a white background.
% The comparison plotter supplies the physical dimensions in centimetres.
function fig=ieeeFigure(name,sz)
    fig=figure('Name',name,'WindowStyle','normal','Color','w', ...
        'Units','centimeters','Position',[2 2 sz]);
end

% Apply publication styling and export the comparison figure.
% The caller chooses vector PDF, high-resolution PNG and editable FIG outputs.
function ieeeFinish(fig,pub,stem,content)
    set(findall(fig,'-property','FontName'),'FontName',pub.font);
    set(findall(fig,'-property','FontSize'),'FontSize',pub.fontSize);
    set(findall(fig,'Type','axes'),'LineWidth',0.6,'Box','on');
    drawnow;
    if ~pub.export,return;end                                        % Return early when the result is already determined.
    if ~exist(pub.folder,'dir'),mkdir(pub.folder);end
    exportgraphics(fig,fullfile(pub.folder,[stem '.pdf']), ...
        'ContentType',content,'BackgroundColor','white');
    exportgraphics(fig,fullfile(pub.folder,[stem '.png']), ...
        'Resolution',pub.resolution,'BackgroundColor','white');
    savefig(fig,fullfile(pub.folder,[stem '.fig']));
    fprintf('IEEE figure exported: %s\n',fullfile(pub.folder,[stem '.pdf']));
end
