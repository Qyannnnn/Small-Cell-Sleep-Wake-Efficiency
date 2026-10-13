
#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/nr-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/lte-ue-rrc.h"
#include "asm-env-v2.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <fstream>
#include <iomanip>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("FypNrMultiCellTest");

static std::ofstream sinrFile;

static void
LogDlSinr(uint32_t ueIndex,
          uint16_t cellId,
          uint16_t rnti,
          double sinrLinear,
          uint16_t bwpId,
          uint8_t streamId)
{
    if (sinrFile.is_open() && sinrLinear > 0.0)
    {
        const double sinrDb = 10.0 * std::log10(sinrLinear);

        sinrFile << std::fixed << std::setprecision(6)
                 << ns3::Simulator::Now().GetSeconds() << ","
                 << ueIndex << ","
                 << cellId << ","
                 << rnti << ","
                 << bwpId << ","
                 << static_cast<unsigned>(streamId) << ","
                 << sinrDb << "\n";
    }
}

int main(int argc, char* argv[])
{
    // ============================================================
    // FYP MULTI-CELL 5G-LENA CONNECTIVITY TEST
    //
    // Topology:
    //   1 MBS + 7 SBSs = 8 gNBs
    //   20 UEs per SBS area = 140 UEs
    //
    // Purpose:
    //   Verify real NR downlink packet delivery before integrating
    //   the ASM sleep-wake scheduler and reinforcement learning.
    //
    // NOTE:
    //   This is a connectivity validation test.
    //   Sleep-wake control is NOT implemented here yet.
    // ============================================================

        // ASM environment: 7 SBSs, 20 UEs per SBS.
    fyp::AsmEnvironment::Config asmConfig;
    asmConfig.numSbs = 7;
    asmConfig.uesPerSbs = 20;

    fyp::AsmEnvironment asmEnv(asmConfig);

    std::cout << "\n=== ASM INITIALIZATION ===\n";
    std::cout << "ASM SBS count: " << asmEnv.NumSbs() << "\n";

    for (uint32_t i = 0; i < asmEnv.NumSbs(); ++i)
    {
        const auto mode = asmEnv.GetSbs(i).Mode();

        std::cout << "SBS" << i
                  << " initial mode: "
                  << (mode == fyp::SbsMode::ACTIVE ? "ACTIVE" : "NOT ACTIVE")
                  << "\n";
    }

    std::cout << "Starting FYP multi-cell simulation."
              << std::endl;

    // ------------------------------------------------------------
    // 1. Create base station nodes
    // ------------------------------------------------------------

    const uint32_t numMbs = 1;
    const uint32_t numSbs = 7;
    const uint32_t numUesPerSbs = 20;
    const uint32_t numUes = numSbs * numUesPerSbs;

    NodeContainer mbsNodes;
    mbsNodes.Create(numMbs);

    NodeContainer sbsNodes;
    sbsNodes.Create(numSbs);

    NodeContainer allGnbNodes;
    allGnbNodes.Add(mbsNodes);
    allGnbNodes.Add(sbsNodes);

    std::cout << "Created " << mbsNodes.GetN()
              << " MBS and " << sbsNodes.GetN()
              << " SBS nodes." << std::endl;

    // ------------------------------------------------------------
    // 2. Position the base stations
    // ------------------------------------------------------------

    MobilityHelper mobility;
    mobility.SetMobilityModel(
        "ns3::ConstantPositionMobilityModel");

    mobility.Install(allGnbNodes);

    // MBS at the centre, height 25 m.
    mbsNodes.Get(0)->GetObject<MobilityModel>()->SetPosition(
        Vector(0.0, 0.0, 25.0));

    // Seven SBSs, height 10 m.
    const Vector sbsPositions[7] = {
        Vector(100.0,    0.0, 10.0),
        Vector(50.0,    86.6, 10.0),
        Vector(-50.0,   86.6, 10.0),
        Vector(-100.0,   0.0, 10.0),
        Vector(-50.0,  -86.6, 10.0),
        Vector(50.0,   -86.6, 10.0),
        Vector(0.0,      0.0, 10.0)
    };

    for (uint32_t i = 0; i < numSbs; ++i)
    {
        sbsNodes.Get(i)->GetObject<MobilityModel>()
            ->SetPosition(sbsPositions[i]);
    }

    std::cout << "Base station positions configured."
              << std::endl;

    // ------------------------------------------------------------
    // 3. Create and position 140 UEs
    // ------------------------------------------------------------

    NodeContainer ueNodes;
    ueNodes.Create(numUes);

    mobility.Install(ueNodes);

    const double pi = 3.14159265358979323846;

    // For each SBS area:
    //   10 UEs at radius 15 m
    //   10 UEs at radius 30 m
    for (uint32_t sbs = 0; sbs < numSbs; ++sbs)
    {
        Vector sbsPosition =
            sbsNodes.Get(sbs)
                ->GetObject<MobilityModel>()
                ->GetPosition();

        for (uint32_t ue = 0; ue < numUesPerSbs; ++ue)
        {
            const uint32_t ueIndex =
                sbs * numUesPerSbs + ue;

            const uint32_t positionOnRing = ue % 10;

            const double radius =
                (ue < 10) ? 15.0 : 30.0;

            const double angle =
                2.0 * pi * positionOnRing / 10.0;

            const double x =
                sbsPosition.x + radius * std::cos(angle);

            const double y =
                sbsPosition.y + radius * std::sin(angle);

            ueNodes.Get(ueIndex)
                ->GetObject<MobilityModel>()
                ->SetPosition(Vector(x, y, 1.5));
        }
    }

    std::cout << "Created and positioned "
              << ueNodes.GetN()
              << " UEs." << std::endl;

    // ------------------------------------------------------------
    // 4. Create 5G-LENA helpers
    // ------------------------------------------------------------

    Ptr<NrPointToPointEpcHelper> epcHelper =
        CreateObject<NrPointToPointEpcHelper>();

    Ptr<IdealBeamformingHelper> beamformingHelper =
        CreateObject<IdealBeamformingHelper>();

    Ptr<NrHelper> nrHelper =
        CreateObject<NrHelper>();

    nrHelper->SetBeamformingHelper(beamformingHelper);
    nrHelper->SetEpcHelper(epcHelper);

    std::cout << "5G-LENA helpers initialized."
              << std::endl;

    // ------------------------------------------------------------
    // 5. Configure NR operating band
    // ------------------------------------------------------------

    // Reuse settings from the verified connectivity test.
    // Frequency, bandwidth and UMi scenario are selected values,
    // not untouched 5G-LENA defaults.
    const double centralFrequency = 3.5e9;
    const double bandwidth = 20e6;
    const uint8_t numCcPerBand = 1;

    CcBwpCreator ccBwpCreator;

    CcBwpCreator::SimpleOperationBandConf bandConf(
        centralFrequency,
        bandwidth,
        numCcPerBand,
        BandwidthPartInfo::UMi_StreetCanyon);

    OperationBandInfo band =
        ccBwpCreator.CreateOperationBandContiguousCc(bandConf);

    nrHelper->InitializeOperationBand(&band);

    BandwidthPartInfoPtrVector allBwps =
        CcBwpCreator::GetAllBwps({band});

    std::cout << "NR operating band configured: "
              << "3.5 GHz, 20 MHz." << std::endl;

    // ------------------------------------------------------------
    // 6. Install NR devices
    // ------------------------------------------------------------

    // gNB index 0 is the MBS.
    // gNB indices 1-7 are the SBSs.
    NetDeviceContainer gnbNetDev =
        nrHelper->InstallGnbDevice(allGnbNodes, allBwps);

    NetDeviceContainer ueNetDev =
        nrHelper->InstallUeDevice(ueNodes, allBwps);

    for (uint32_t i = 0; i < gnbNetDev.GetN(); ++i)
    {
        nrHelper->GetGnbPhy(gnbNetDev.Get(i), 0)
            ->SetAttribute(
                "Numerology",
                UintegerValue(1));

        // Provisional test value; MBS and SBS transmit powers
        // will be reviewed for the final experiments.
        nrHelper->GetGnbPhy(gnbNetDev.Get(i), 0)
            ->SetAttribute(
                "TxPower",
                DoubleValue(23.0));

        DynamicCast<NrGnbNetDevice>(
            gnbNetDev.Get(i))->UpdateConfig();
    }

    for (uint32_t i = 0; i < ueNetDev.GetN(); ++i)
    {
        DynamicCast<NrUeNetDevice>(
            ueNetDev.Get(i))->UpdateConfig();
    }

    std::cout << "Installed " << gnbNetDev.GetN()
              << " NR gNB devices and "
              << ueNetDev.GetN()
              << " NR UE devices." << std::endl;

    // ------------------------------------------------------------
    // 7. Connect remote host to 5G core
    // ------------------------------------------------------------

    Ptr<Node> pgw = epcHelper->GetPgwNode();

    NodeContainer remoteHostContainer;
    remoteHostContainer.Create(1);

    Ptr<Node> remoteHost =
        remoteHostContainer.Get(0);

    InternetStackHelper internet;
    internet.Install(remoteHostContainer);

    PointToPointHelper p2ph;

    p2ph.SetDeviceAttribute(
        "DataRate",
        DataRateValue(DataRate("100Gb/s")));

    p2ph.SetChannelAttribute(
        "Delay",
        TimeValue(MilliSeconds(1)));

    NetDeviceContainer internetDevices =
        p2ph.Install(pgw, remoteHost);

    // Diagnostic: capture packets on the remote-host to PGW link.
    p2ph.EnablePcapAll("fyp-multi-cell-backhaul");

    Ipv4AddressHelper ipv4h;
    ipv4h.SetBase("1.0.0.0", "255.0.0.0");

    Ipv4InterfaceContainer internetIpIfaces =
        ipv4h.Assign(internetDevices);

    std::cout << "Remote host connected to 5G core."
              << std::endl;

    // ------------------------------------------------------------
    // 8. Configure remote host routing
    // ------------------------------------------------------------

    Ipv4StaticRoutingHelper ipv4RoutingHelper;

    Ptr<Ipv4StaticRouting> remoteHostStaticRouting =
        ipv4RoutingHelper.GetStaticRouting(
            remoteHost->GetObject<Ipv4>());

    remoteHostStaticRouting->AddNetworkRouteTo(
        Ipv4Address("7.0.0.0"),
        Ipv4Mask("255.0.0.0"),
        1);

    std::cout << "Remote host routing configured."
              << std::endl;

    // ------------------------------------------------------------
    // 9. Assign IP addresses to all UEs
    // ------------------------------------------------------------

    internet.Install(ueNodes);

    Ipv4InterfaceContainer ueIpIface =
        epcHelper->AssignUeIpv4Address(ueNetDev);

    for (uint32_t i = 0; i < ueNodes.GetN(); ++i)
    {
        Ptr<Ipv4StaticRouting> ueStaticRouting =
            ipv4RoutingHelper.GetStaticRouting(
                ueNodes.Get(i)->GetObject<Ipv4>());

        ueStaticRouting->SetDefaultRoute(
            epcHelper->GetUeDefaultGatewayAddress(),
            1);
    }

    std::cout << "Assigned IP addresses to "
              << ueIpIface.GetN()
              << " UEs." << std::endl;

    std::cout << "First UE IP: "
            << ueIpIface.GetAddress(0) << std::endl;

    std::cout << "Last UE IP: "
            << ueIpIface.GetAddress(numUes - 1) << std::endl;

    // ------------------------------------------------------------
    // 10. Attach UEs to the nearest gNB
    // ------------------------------------------------------------

    std::cout << "\n=== NR gNB CELL MAPPING ===\n";

    for (uint32_t i = 0; i < gnbNetDev.GetN(); ++i)
    {
        Ptr<NrGnbNetDevice> gnb =
            DynamicCast<NrGnbNetDevice>(gnbNetDev.Get(i));

        std::cout << (i == 0 ? "MBS" : "SBS")
                << " index=" << i
                << " cellId=" << gnb->GetCellId()
                << std::endl;
    }

    nrHelper->AttachToClosestEnb(
        ueNetDev,
        gnbNetDev);

    // Connect the downlink SINR trace for every UE
    for (uint32_t i = 0; i < ueNetDev.GetN(); ++i)
    {
        Ptr<NrUePhy> uePhy = nrHelper->GetUePhy(ueNetDev.Get(i), 0);

        uePhy->TraceConnectWithoutContext(
            "DlDataSinr",
            MakeBoundCallback(&LogDlSinr, i));
    }

    std::cout << "UE attachment initiated."
              << std::endl;

    // ------------------------------------------------------------
    // 11. Install UDP servers on all UEs
    // ------------------------------------------------------------

    const uint16_t port = 1234;

    UdpServerHelper udpServer(port);

    ApplicationContainer serverApps =
        udpServer.Install(ueNodes);

    serverApps.Start(Seconds(2.0));
    // ------------------------------------------------------------
    // ASM transition experiment during NR simulation
    // ------------------------------------------------------------

    Simulator::Schedule(Seconds(3.5), [&asmEnv]() {
        std::cout << "\n[ASM] Time = "
                << Simulator::Now().GetSeconds()
                << " s: Request SBS0 -> SM2\n";

        std::vector<fyp::SbsMode> actions(
            asmEnv.NumSbs(), fyp::SbsMode::ACTIVE);

        actions[0] = fyp::SbsMode::SM2;

        asmEnv.Step(actions);

        std::cout << "[ASM] SBS0 current mode value = "
                << static_cast<uint32_t>(asmEnv.GetSbs(0).Mode())
                << "\n";
    });

    Simulator::Schedule(Seconds(3.6), [&asmEnv]() {
        std::cout << "[ASM] Time = "
                << Simulator::Now().GetSeconds()
                << " s: SBS0 mode value = "
                << static_cast<uint32_t>(asmEnv.GetSbs(0).Mode())
                << "\n";
    });
    // ------------------------------------------------------------
    // SBS0 runtime radio-power experiment
    // ------------------------------------------------------------

    // SBS0 is gNB device index 1.
    // Index 0 belongs to the MBS.
    Ptr<NrGnbPhy> sbs0Phy =
        nrHelper->GetGnbPhy(gnbNetDev.Get(1), 0);

    // Reduce SBS0 transmission power at 3.7 seconds.
    Simulator::Schedule(Seconds(3.7), [sbs0Phy]() {
        std::cout << "[RADIO] Time = "
                << Simulator::Now().GetSeconds()
                << " s: SBS0 power before = "
                << sbs0Phy->GetTxPower()
                << " dBm\n";

        sbs0Phy->SetTxPower(-20.0);

        std::cout << "[RADIO] SBS0 power after = "
                << sbs0Phy->GetTxPower()
                << " dBm\n";
    });

    // Restore SBS0 transmission power at 4.7 seconds.
    Simulator::Schedule(Seconds(4.7), [sbs0Phy]() {
        sbs0Phy->SetTxPower(23.0);

        std::cout << "[RADIO] Time = "
                << Simulator::Now().GetSeconds()
                << " s: SBS0 restored power = "
                << sbs0Phy->GetTxPower()
                << " dBm\n";
    });
    serverApps.Stop(Seconds(8.0));

    std::cout << "Installed UDP servers on "
              << serverApps.GetN()
              << " UEs." << std::endl;

    // ------------------------------------------------------------
    // 12. Install UDP clients on remote host
    // ------------------------------------------------------------

    // Send 10 packets to each UE.
    // Total intended packets: 140 * 10 = 1400.
    const uint32_t packetsPerUe = 10;
    const uint32_t packetSize = 100;

    ApplicationContainer clientApps;

    for (uint32_t i = 0; i < numUes; ++i)
    {
        UdpClientHelper udpClient(
            ueIpIface.GetAddress(i),
            port);

        udpClient.SetAttribute(
            "MaxPackets",
            UintegerValue(packetsPerUe));

        udpClient.SetAttribute(
            "Interval",
            TimeValue(MilliSeconds(100)));

        udpClient.SetAttribute(
            "PacketSize",
            UintegerValue(packetSize));

        ApplicationContainer app =
            udpClient.Install(remoteHost);

        clientApps.Add(app);
    }

    for (uint32_t i = 0; i < clientApps.GetN(); ++i)
    {
        clientApps.Get(i)->SetStartTime(
            Seconds(3.0 + i * 0.01));
    }
    clientApps.Stop(Seconds(8.0));

    std::cout << "Installed " << clientApps.GetN()
              << " UDP clients." << std::endl;

    // ------------------------------------------------------------
    // 13. Run simulation
    // ------------------------------------------------------------

    std::cout << "Running multi-cell simulation..."
              << std::endl;

    Simulator::Stop(Seconds(8.0));

    // Create CSV file for downlink SINR measurements
    sinrFile.open("fyp-nr-sinr.csv", std::ios::out | std::ios::trunc);

    if (!sinrFile.is_open())
    {
        NS_ABORT_MSG("Cannot open fyp-nr-sinr.csv");
    }

    sinrFile << "time_s,ue_index,cell_id,rnti,bwp_id,stream_id,sinr_db\n";

    Simulator::Run();

    // ------------------------------------------------------------
    // 14. Check packet reception
    // ------------------------------------------------------------

    // Diagnostic: check whether each UE has connected to a gNB.
    uint32_t connectedUes = 0;

    for (uint32_t i = 0; i < ueNetDev.GetN(); ++i)
    {
        Ptr<NrUeNetDevice> ueDevice =
            DynamicCast<NrUeNetDevice>(ueNetDev.Get(i));

        Ptr<LteUeRrc> ueRrc = ueDevice->GetRrc();

        if (ueRrc->GetState() == LteUeRrc::CONNECTED_NORMALLY)
        {
            ++connectedUes;
        }
        if (i < 5)
        {
            std::cout << "UE " << i
                    << " RRC serving cell ID: "
                    << ueDevice->GetRrc()->GetCellId()
                    << std::endl;
        }
    }

    std::cout << "UEs connected to gNBs: "
            << connectedUes << "/" << numUes
            << std::endl;

    // Diagnostic: count UDP packets transmitted by all clients.
    uint64_t totalTransmitted = 0;
    uint32_t clientsWithPackets = 0;

    for (uint32_t i = 0; i < clientApps.GetN(); ++i)
    {
        Ptr<UdpClient> client =
            DynamicCast<UdpClient>(clientApps.Get(i));

        const uint64_t transmitted = client->GetTotalTx();

        totalTransmitted += transmitted;

        if (transmitted > 0)
        {
            ++clientsWithPackets;
        }
    }

    std::cout << "UDP client bytes transmitted: "
              << totalTransmitted << std::endl;

    std::cout << "UDP clients transmitting: "
            << clientsWithPackets << "/" << numUes
            << std::endl;

    uint64_t totalReceived = 0;
    uint32_t uesWithPackets = 0;

    for (uint32_t i = 0; i < serverApps.GetN(); ++i)
    {
        Ptr<UdpServer> server =
            DynamicCast<UdpServer>(
                serverApps.Get(i));

        const uint64_t received =
            server->GetReceived();

        totalReceived += received;

        if (received > 0)
        {
            ++uesWithPackets;
        }
    }

    const uint64_t totalIntendedPackets =
        static_cast<uint64_t>(numUes) * packetsPerUe;

    const double deliveryRatio =
        (totalIntendedPackets > 0)
            ? 100.0 * totalReceived / totalIntendedPackets
            : 0.0;

    std::cout << "\n========== MULTI-CELL RESULTS =========="
              << std::endl;

    std::cout << "MBS count: " << numMbs
              << std::endl;

    std::cout << "SBS count: " << numSbs
              << std::endl;

    std::cout << "UE count: " << numUes
              << std::endl;

    std::cout << "UDP packets intended: "
              << totalIntendedPackets
              << std::endl;

    std::cout << "UDP packets received: "
              << totalReceived
              << std::endl;

    std::cout << "Packet delivery ratio: "
              << deliveryRatio
              << "%" << std::endl;

    std::cout << "UEs receiving at least one packet: "
              << uesWithPackets << "/" << numUes
              << std::endl;

    const bool connectivityPassed =
        (uesWithPackets == numUes);

    if (connectivityPassed)
    {
        std::cout
            << "PASS: All " << numUes
            << " UEs received downlink traffic!"
            << std::endl;
    }
    else
    {
        std::cout
            << "FAIL: Some UEs received no downlink traffic."
            << std::endl;
    }

    std::cout << "========================================\n"
              << std::endl;

    sinrFile.close();
    Simulator::Destroy();

    return connectivityPassed ? 0 : 1;
}
